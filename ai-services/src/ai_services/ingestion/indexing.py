"""Embed and verify immutable transcript chunks without implementing job status or worker orchestration."""

import json
import logging
from dataclasses import dataclass
from hashlib import sha256
from uuid import UUID

from werkzeug.exceptions import NotFound

from ai_services.config.embeddings import EmbeddingSettings
from ai_services.config.indexing import IndexingSettings
from ai_services.guardrails.privacy import TextMasker
from ai_services.ingestion.chunking import CHUNKER_VERSION, PreparedChunk, fits_chunk
from ai_services.ingestion.embeddings import OpenAIEmbedder, validate_vectors
from ai_services.ingestion.preparation import prepare_meeting
from ai_services.ingestion.tokenizer import DEFAULT_TOKENIZER_PATH, load_tokenizer
from ai_services.observability.diagnostics import operation
from ai_services.observability.qa_tracing import observation
from ai_services.storage.conversations import ConversationStore
from ai_services.storage.transcript_chunks import TranscriptChunkStore

logger = logging.getLogger(__name__)


class MeetingUnavailableError(RuntimeError):
    """Abort writes or successful completion when a meeting or its owning session is inactive."""


@dataclass(frozen=True)
class IndexingResult:
    """Return verified identifiers and model provenance without raw vectors or source content."""

    meeting_id: str
    chunk_ids: tuple[str, ...]
    embedding_model: str
    verified: bool = True


def validate_chunks(chunks: list[PreparedChunk], model: str, encoding) -> None:
    """Reject malformed, mixed-scope or incompatible prepared data before any provider calls."""
    if not chunks:
        raise ValueError("No prepared transcript chunks were supplied for indexing.")
    first = chunks[0]
    try:
        for identifier in (first.tenantid, first.sessionid, first.meeting_id):
            if str(UUID(identifier)) != identifier:
                raise ValueError
    except (ValueError, AttributeError, TypeError):
        raise ValueError(
            "Prepared chunks require canonical tenant, session and meeting UUIDs."
        ) from None
    for index, chunk in enumerate(chunks):
        if (chunk.tenantid, chunk.sessionid, chunk.meeting_id) != (
            first.tenantid,
            first.sessionid,
            first.meeting_id,
        ):
            raise ValueError(
                "A transcript indexing operation must contain exactly one meeting scope."
            )
        if type(chunk.chunk_index) is not int or chunk.chunk_index != index:
            raise ValueError("Prepared chunk indices must be contiguous and zero-based.")
        metadata = chunk.meta_data
        if (
            metadata.get("embedding_model") != model
            or metadata.get("chunker_version") != CHUNKER_VERSION
            or metadata.get("pii_policy") != "mask"
        ):
            raise ValueError(
                "Prepared chunk model, chunker version or privacy policy is incompatible."
            )
        expected_id = sha256(f"{chunk.meeting_id}:{CHUNKER_VERSION}:{index}".encode()).hexdigest()
        if chunk.chunk_id != expected_id:
            raise ValueError(
                "Prepared chunk IDs do not match their immutable meeting/version/index."
            )
        if not chunk.chunk_text.strip() or not fits_chunk(chunk.chunk_text, encoding):
            raise ValueError("Prepared chunk text exceeds the token/byte budget or is empty.")
        try:
            json.dumps(metadata, allow_nan=False)
        except (ValueError, TypeError):
            raise ValueError("Prepared chunk metadata must contain valid JSON values.") from None


class TranscriptIndexer:
    """Coordinate bounded provider batches and exact readback using reusable backend clients."""

    def __init__(self, config, milvus, *, embedder=None):
        """Validate settings without opening an embedding connection or persisting vectors."""
        self.embedding = EmbeddingSettings.from_config(config)
        self.options = IndexingSettings.from_config(config)
        self.encoding = load_tokenizer(str(config.get("TOKENIZER_PATH") or DEFAULT_TOKENIZER_PATH))
        self.milvus = milvus
        self.store = TranscriptChunkStore(milvus)
        self.embedder = embedder
        self._owns_embedder = embedder is None

    def embed_and_upsert(self, chunks: list[PreparedChunk], *, ensure_active) -> None:
        """Validate and write bounded batches while keeping vectors local to each provider call."""
        validate_chunks(chunks, self.embedding.model, self.encoding)
        ensure_active()
        self.milvus.validate_collection(self.embedding.dimension)
        ensure_active()
        if self.embedder is None:
            self.embedder = OpenAIEmbedder(self.embedding, timeout=self.options.embedding_timeout)
        for start in range(0, len(chunks), self.options.batch_size):
            ensure_active()
            batch = chunks[start : start + self.options.batch_size]
            with (
                observation(
                    "ingestion.embed",
                    metadata={
                        "batch_index": start // self.options.batch_size,
                        "batch_chunks": len(batch),
                    },
                ),
                operation(
                    logger,
                    "ingestion.embed",
                    meeting_id=batch[0].meeting_id,
                    batch_index=start // self.options.batch_size,
                    chunks=len(batch),
                    model=self.embedding.model,
                    dimension=self.embedding.dimension,
                ),
            ):
                vectors = self.embedder.embed([chunk.chunk_text for chunk in batch])
                validate_vectors(vectors, len(batch), self.embedding.dimension)
            ensure_active()
            with (
                observation(
                    "ingestion.upsert",
                    metadata={
                        "batch_index": start // self.options.batch_size,
                        "batch_chunks": len(batch),
                    },
                ),
                operation(
                    logger,
                    "ingestion.upsert",
                    meeting_id=batch[0].meeting_id,
                    batch_index=start // self.options.batch_size,
                    chunks=len(batch),
                ),
            ):
                self.store.upsert(batch, vectors)
            # Vectors are transient batch data, never included in results or graph state.
            del vectors
            ensure_active()

    def verify(self, chunks: list[PreparedChunk], *, ensure_active) -> IndexingResult:
        """Verify all expected records before returning a result that can permit ready status."""
        validate_chunks(chunks, self.embedding.model, self.encoding)
        self.store.verify(
            chunks,
            batch_size=self.options.batch_size,
            attempts=self.options.verify_attempts,
            interval=self.options.verify_interval,
            ensure_active=ensure_active,
        )
        ensure_active()
        logger.info(
            "Transcript indexing verified meeting_id=%s chunks=%s",
            chunks[0].meeting_id,
            len(chunks),
        )
        return IndexingResult(
            chunks[0].meeting_id, tuple(chunk.chunk_id for chunk in chunks), self.embedding.model
        )

    def index(self, chunks: list[PreparedChunk], *, ensure_active) -> IndexingResult:
        """Trace manual indexing with the same write and verification stages used by LangGraph."""
        with observation("ingestion.embed_and_upsert"):
            self.embed_and_upsert(chunks, ensure_active=ensure_active)
        with observation("ingestion.verify"):
            return self.verify(chunks, ensure_active=ensure_active)

    def close(self) -> None:
        """Release only an embedder created by this indexer, keeping shared Milvus ownership external."""
        if self._owns_embedder and self.embedder is not None:
            self.embedder.close()
            self.embedder = None


def index_meeting(
    store: ConversationStore,
    session_id: str,
    meeting_id: str,
    config,
    indexer: TranscriptIndexer,
    *,
    masker: TextMasker | None = None,
) -> IndexingResult:
    """Prepare one active source and index it with short scoped activity reads between network calls."""

    def ensure_active() -> None:
        """Release SQLite before provider calls and reject deletion without changing any status."""
        with store._connection() as connection:
            row = connection.execute(
                "SELECT 1 FROM meeting WHERE tenantid=? AND sessionid=? AND meeting_id=? AND is_active_data=TRUE",
                (store.tenant_id, session_id, meeting_id),
            ).fetchone()
            if row is None or store._session_record(connection, session_id) is None:
                raise MeetingUnavailableError(
                    "Meeting is no longer active in this tenant and session; indexing stopped."
                )

    ensure_active()
    try:
        chunks = prepare_meeting(store, session_id, meeting_id, config, masker=masker)
    except NotFound:
        raise MeetingUnavailableError(
            "Meeting is no longer active in this tenant and session; indexing stopped."
        ) from None
    return indexer.index(chunks, ensure_active=ensure_active)
