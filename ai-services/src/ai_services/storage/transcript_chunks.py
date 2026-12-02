"""Upsert protected transcript chunks and verify exact scoped records in the existing collection."""

import json
import logging
from copy import deepcopy
from time import sleep

from grpc import RpcError
from pymilvus import MilvusException

from ai_services.ingestion.chunking import PreparedChunk
from ai_services.ingestion.embeddings import validate_vectors
from ai_services.storage.milvus import MilvusConnection

logger = logging.getLogger(__name__)


class ChunkStorageError(RuntimeError):
    """Expose safe chunk persistence or verification failures without provider details."""


def chunk_record(chunk: PreparedChunk) -> dict:
    """Project safe chunk fields and compact citation metadata without repeating fragment text."""
    metadata = deepcopy(chunk.meta_data)
    for fragment in metadata.get("fragments", []):
        fragment.pop("text", None)
    return {
        "chunk_id": chunk.chunk_id,
        "tenantid": chunk.tenantid,
        "sessionid": chunk.sessionid,
        "meeting_id": chunk.meeting_id,
        "chunk_index": chunk.chunk_index,
        "chunk_text": chunk.chunk_text,
        "meta_data": metadata,
    }


class TranscriptChunkStore:
    """Use the existing shared Milvus connection without changing schema, indexes or collections."""

    def __init__(self, connection: MilvusConnection):
        """Retain connection ownership outside per-batch vectors and workflow state."""
        self.connection = connection

    def upsert(self, chunks: list[PreparedChunk], vectors: list[list[float]]) -> None:
        """Upsert complete dense records while letting Milvus generate sparse BM25 output."""
        validate_vectors(vectors, len(chunks))
        records = [
            {**chunk_record(chunk), "dense_vector": vector}
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        try:
            self.connection.get_client().upsert(
                collection_name=self.connection.settings.collection_name,
                data=records,
                timeout=self.connection.settings.timeout,
            )
        except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
            logger.error("Milvus chunk upsert failed error_type=%s", type(error).__name__)
            self.connection.close()
            raise ChunkStorageError(
                "Zilliz chunk write failed. Retry the same meeting to recover partial writes."
            ) from None
        logger.info("Milvus transcript batch upsert acknowledged chunks=%s", len(chunks))

    def verify(
        self,
        chunks: list[PreparedChunk],
        *,
        batch_size: int,
        attempts: int,
        interval: float,
        ensure_active,
    ) -> None:
        """Read each expected ID with strong consistency and validate scope, position, text and metadata."""
        for attempt in range(attempts):
            missing = 0
            for start in range(0, len(chunks), batch_size):
                ensure_active()
                batch = chunks[start : start + batch_size]
                first = batch[0]
                clauses = [
                    f"{field} == {json.dumps(value)}"
                    for field, value in (
                        ("tenantid", first.tenantid),
                        ("sessionid", first.sessionid),
                        ("meeting_id", first.meeting_id),
                    )
                ]
                clauses.append("chunk_id in " + json.dumps([chunk.chunk_id for chunk in batch]))
                try:
                    rows = self.connection.get_client().query(
                        collection_name=self.connection.settings.collection_name,
                        filter=" and ".join(clauses),
                        output_fields=[
                            "chunk_id",
                            "tenantid",
                            "sessionid",
                            "meeting_id",
                            "chunk_index",
                            "chunk_text",
                            "meta_data",
                        ],
                        consistency_level="Strong",
                        limit=len(batch),
                        timeout=self.connection.settings.timeout,
                    )
                except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
                    logger.error(
                        "Milvus chunk verification read failed error_type=%s", type(error).__name__
                    )
                    self.connection.close()
                    raise ChunkStorageError(
                        "Could not verify Zilliz chunks. Check read access and retry this meeting."
                    ) from None
                if not isinstance(rows, list):
                    raise ChunkStorageError("Zilliz verification returned invalid record data.")
                logger.info(
                    "ingestion.verify_read meeting_id=%s batch_index=%s expected_chunks=%s returned_chunks=%s attempt=%s",
                    first.meeting_id,
                    start // batch_size,
                    len(batch),
                    len(rows),
                    attempt + 1,
                )
                expected = {chunk.chunk_id: chunk_record(chunk) for chunk in batch}
                seen = set()
                for row in rows:
                    identity = row.get("chunk_id") if isinstance(row, dict) else None
                    if (
                        not isinstance(identity, str)
                        or identity not in expected
                        or identity in seen
                    ):
                        raise ChunkStorageError(
                            "Zilliz verification returned unexpected or duplicate chunk IDs."
                        )
                    mismatched = [
                        field
                        for field, value in expected[identity].items()
                        if row.get(field) != value
                    ]
                    if mismatched:
                        raise ChunkStorageError(
                            f"Zilliz chunk verification mismatch for chunk {identity}: fields {', '.join(mismatched)}."
                        )
                    seen.add(identity)
                missing += len(expected.keys() - seen)
            ensure_active()
            if not missing:
                logger.info(
                    "Milvus transcript verification passed chunks=%s attempts=%s meeting_id=%s",
                    len(chunks),
                    attempt + 1,
                    chunks[0].meeting_id,
                )
                return
            logger.warning(
                "Milvus transcript visibility pending missing_chunks=%s attempt=%s meeting_id=%s",
                missing,
                attempt + 1,
                chunks[0].meeting_id,
            )
            if attempt + 1 < attempts:
                sleep(interval)
        raise ChunkStorageError(
            "Zilliz verification timed out: expected chunk IDs are not all readable in this meeting scope. Retry the same meeting."
        )
