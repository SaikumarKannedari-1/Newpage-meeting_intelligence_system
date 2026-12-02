"""Read protected hybrid-search evidence with authoritative scope and exact citation coordinates."""

import json
import logging
import re
from hashlib import sha256
from time import perf_counter

from grpc import RpcError
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pymilvus import AnnSearchRequest, MilvusException, RRFRanker

from ai_services.config.embeddings import EMBEDDING_DIMENSION, EMBEDDING_MODEL, EmbeddingSettings
from ai_services.guardrails.privacy import build_masker
from ai_services.ingestion.chunking import CHUNKER_VERSION
from ai_services.ingestion.embeddings import OpenAIEmbedder, validate_vectors
from ai_services.observability.qa_tracing import stage
from ai_services.retrieval.budget import RequestBudget
from ai_services.retrieval.scope import EvidenceUnavailable, MeetingScope

logger = logging.getLogger(__name__)
OUTPUT_FIELDS = [
    "chunk_id",
    "tenantid",
    "sessionid",
    "meeting_id",
    "chunk_index",
    "chunk_text",
    "meta_data",
]


PRIMARY_KEY_FIELD = "chunk_id"
# Candidates fetched per search leg before fusion. Only ``limit_per_meeting`` (at most 5) reach
# the model, so a wide pool improves recall without growing the chat context budget.
CANDIDATE_POOL = 60
# Reciprocal-rank-fusion damping constant. This is unrelated to the candidate pool size.
RRF_SMOOTHING = 60
# Relative weight of dense (semantic) results against BM25 (exact tokens) in fusion. BM25 cannot
# match spelling variants such as "roll out" vs "rollout", so equal weights let its noisy list
# outvote the dense list. Milvus's RRFRanker has no per-leg weights, so the dense request is
# repeated this many times; each repetition contributes 1 / (RRF_SMOOTHING + rank).
DENSE_WEIGHT = 2


class RetrievalError(RuntimeError):
    """Distinguish failed service reads from a successful search with no evidence."""


def hit_primary_key(hit: dict) -> object:
    """Return a hit's own primary key, or None when the hit carries none.

    pymilvus 3 keys the primary key by its field name (``chunk_id``) while older SDKs used
    ``"id"``; both are accepted. Only top-level keys are read because ``Hit.get`` falls back to
    the entity, which would make the comparison against the entity's own chunk ID vacuous.
    """
    for key in (PRIMARY_KEY_FIELD, "id"):
        if key in hit:
            return hit[key]
    return None


def invalid_evidence(
    reason: str, message: str, meeting_id: str | None = None, **details: object
) -> RetrievalError:
    """Log a safe reason code, then return the public error for the caller to raise.

    Callers must pass only field names, types and counts in ``details``; never transcript text.
    """
    logger.error(
        "retrieval.invalid_evidence reason=%s meeting_id=%s%s",
        reason,
        meeting_id or "-",
        "".join(f" {key}={value}" for key, value in details.items()),
    )
    error = RetrievalError(message)
    error.reason = reason
    return error


class CitationCoordinate(BaseModel):
    """Expose protected speaker aliases and original turn coordinates, never original PII."""

    model_config = ConfigDict(strict=True, extra="forbid")
    turn_id: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    timestamp: str
    speaker: str


class EvidenceChunk(BaseModel):
    """Project only verified fields needed by future answer generation and citation validation."""

    model_config = ConfigDict(strict=True, extra="forbid")
    chunk_id: str
    meeting_id: str
    revision_id: str
    meeting_date: str
    chunk_index: int = Field(ge=0)
    text: str
    section: str
    citations: list[CitationCoordinate]


class MeetingEvidence:
    """Provide per-question read-only tools using the existing collection and embedding adapter."""

    def __init__(self, store, milvus, config, scope: MeetingScope, *, embedder=None, masker=None):
        """Inject external boundaries for offline tests and keep scope outside model-controlled inputs."""
        self.store, self.milvus, self.config, self.scope = store, milvus, config, scope
        self.embedder, self.masker = embedder, masker
        self._owns_embedder = embedder is None
        self._issued: dict[str, EvidenceChunk] = {}
        self.budget: RequestBudget | None = None

    def require_available(self) -> None:
        """Check the request deadline and authoritative selection before or after external work."""
        self._timeout()
        self.scope.require_ready(self.store)
        self._timeout()

    def _timeout(self) -> float:
        """Cap remote reads by the current request budget when invoked by the Q&A agent."""
        return (
            self.budget.remaining(self.milvus.settings.timeout)
            if self.budget
            else self.milvus.settings.timeout
        )

    def protect_query(self, query: str, meeting_id: str) -> str:
        """Prepare a per-meeting question for chat without disclosing original speaker labels."""
        self.require_available()
        if meeting_id not in self.scope.meeting_ids:
            raise EvidenceUnavailable("The selected meeting is unavailable.")
        protected = self._query(query, self._preview(meeting_id))
        self.require_available()
        return protected

    def _filter(self, meeting_id: str) -> str:
        """Escape every scalar even though scope identifiers have already been validated."""
        return " and ".join(
            f"{key} == {json.dumps(value)}"
            for key, value in (
                ("tenantid", self.store.tenant_id),
                ("sessionid", self.scope.session_id),
                ("meeting_id", meeting_id),
            )
        )

    def _preview(self, meeting_id: str) -> dict:
        """Read local originals solely for coordinate validation and speaker alias mapping."""
        preview = self.store.get_file(self.scope.session_id, meeting_id)
        if preview is None:
            raise EvidenceUnavailable("The selected meeting is no longer available.")
        return preview

    def _query(self, query: str, preview: dict) -> str:
        """Replace named speakers with index aliases locally, then mask all other query PII."""
        speakers = list(dict.fromkeys(turn["speaker"] for turn in preview["turns"]))
        aliases = {
            speaker.casefold(): f"Speaker {index + 1}" for index, speaker in enumerate(speakers)
        }
        if speakers:
            pattern = (
                r"(?<!\w)(?:"
                + "|".join(re.escape(name) for name in sorted(speakers, key=len, reverse=True))
                + r")(?!\w)"
            )
            query = re.sub(
                pattern, lambda match: aliases[match[0].casefold()], query, flags=re.IGNORECASE
            )
        if self.masker is None:
            self.masker = build_masker(self.config)
        protected = self.masker.mask(query)
        if not protected.strip() or len(protected) > 4000:
            raise EvidenceUnavailable("The question could not be prepared safely for search.")
        return protected

    def _chunk(self, row: dict, meeting_id: str, preview: dict) -> EvidenceChunk:
        """Reject wrong-scope, incompatible or fabricated source references before exposing evidence."""
        try:
            metadata = row["meta_data"]
            index = row["chunk_index"]
            if (row["tenantid"], row["sessionid"], row["meeting_id"]) != (
                self.store.tenant_id,
                self.scope.session_id,
                meeting_id,
            ):
                raise ValueError
            if (
                type(index) is not int
                or index < 0
                or metadata["chunker_version"] != CHUNKER_VERSION
                or metadata["embedding_model"] != EMBEDDING_MODEL
                or metadata["pii_policy"] != "mask"
            ):
                raise ValueError
            expected_id = sha256(f"{meeting_id}:{CHUNKER_VERSION}:{index}".encode()).hexdigest()
            if (
                row["chunk_id"] != expected_id
                or not isinstance(row["chunk_text"], str)
                or not row["chunk_text"].strip()
                or len(row["chunk_text"].encode()) > 16384
            ):
                raise ValueError
            turns = {turn["id"]: turn for turn in preview["turns"]}
            aliases = {
                name: f"Speaker {i + 1}"
                for i, name in enumerate(
                    dict.fromkeys(turn["speaker"] for turn in preview["turns"])
                )
            }
            coordinates = []
            seen = set()
            for fragment in metadata["fragments"]:
                turn = turns[fragment["turn_id"]]
                if (
                    fragment["line_start"],
                    fragment["line_end"],
                    fragment["original_timestamp"],
                    fragment["speaker"],
                ) != (
                    turn["lineNumber"],
                    turn["endLineNumber"],
                    turn["originalTimestamp"],
                    aliases[turn["speaker"]],
                ):
                    raise ValueError
                if turn["id"] not in seen:
                    coordinates.append(
                        CitationCoordinate(
                            turn_id=turn["id"],
                            line_start=fragment["line_start"],
                            line_end=fragment["line_end"],
                            timestamp=fragment["original_timestamp"],
                            speaker=fragment["speaker"],
                        )
                    )
                    seen.add(turn["id"])
            if not coordinates:
                raise ValueError
            return EvidenceChunk(
                chunk_id=expected_id,
                meeting_id=meeting_id,
                revision_id=preview["revisionId"],
                meeting_date=preview["date"],
                chunk_index=index,
                text=row["chunk_text"],
                section=metadata["section_title"],
                citations=coordinates,
            )
        except (KeyError, TypeError, ValueError, ValidationError) as error:
            raise invalid_evidence(
                "incompatible_source_references",
                "Indexed evidence has incompatible source references. Reindex this transcript before using it for answers.",
                meeting_id,
                error_type=type(error).__name__,
            ) from None

    @stage("retrieval.search", "retriever")
    def search(self, query: str, limit_per_meeting: int = 3) -> dict:
        """Search each selected meeting using COSINE dense and BM25 text requests fused by RRF."""
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > 2000
            or type(limit_per_meeting) is not int
            or not 1 <= limit_per_meeting <= 5
        ):
            raise EvidenceUnavailable(
                "Use a question of 1–2000 characters and a result limit of 1–5 per meeting."
            )
        self.require_available()
        self.milvus.validate_collection(EMBEDDING_DIMENSION)
        results, coverage = [], []
        search_started, embed_ms, milvus_ms = perf_counter(), 0.0, 0.0
        for meeting_id in self.scope.meeting_ids:
            self.require_available()
            preview = self._preview(meeting_id)
            protected = self._query(query.strip(), preview)
            embed_started = perf_counter()
            if self.embedder is None:
                self.embedder = OpenAIEmbedder(
                    EmbeddingSettings.from_config(self.config),
                    timeout=float(self.config.get("OPENAI_EMBEDDING_TIMEOUT") or 30),
                )
            embedding_timeout = float(self.config.get("OPENAI_EMBEDDING_TIMEOUT") or 30)
            vectors = (
                self.embedder.embed([protected], timeout=self.budget.remaining(embedding_timeout))
                if self.budget
                else self.embedder.embed([protected])
            )
            validate_vectors(vectors, 1)
            embed_ms += (perf_counter() - embed_started) * 1000
            self.require_available()
            requests = [
                *(
                    AnnSearchRequest(
                        [vectors[0]],
                        "dense_vector",
                        {"metric_type": "COSINE"},
                        limit=CANDIDATE_POOL,
                        expr=self._filter(meeting_id),
                    )
                    for _ in range(DENSE_WEIGHT)
                ),
                AnnSearchRequest(
                    [protected],
                    "sparse_vector",
                    {"metric_type": "BM25"},
                    limit=CANDIDATE_POOL,
                    expr=self._filter(meeting_id),
                ),
            ]
            timeout = self._timeout()
            milvus_started = perf_counter()
            try:
                batches = self.milvus.get_client().hybrid_search(
                    collection_name=self.milvus.settings.collection_name,
                    reqs=requests,
                    ranker=RRFRanker(RRF_SMOOTHING),
                    limit=limit_per_meeting,
                    output_fields=OUTPUT_FIELDS,
                    consistency_level="Strong",
                    timeout=timeout,
                )
            except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
                logger.error(
                    "retrieval.search_failed error_type=%s meeting_id=%s",
                    type(error).__name__,
                    meeting_id,
                )
                failure = RetrievalError(
                    "The search service could not retrieve meeting evidence. Retry the question."
                )
                failure.reason = "milvus_search_failed"
                raise failure from None
            milvus_ms += (perf_counter() - milvus_started) * 1000
            if (
                not isinstance(batches, list)
                or len(batches) != 1
                or not isinstance(batches[0], list)
                or len(batches[0]) > limit_per_meeting
            ):
                raise invalid_evidence(
                    "invalid_response_shape",
                    "The search service returned an invalid evidence response.",
                    meeting_id,
                    response_type=type(batches).__name__,
                    batch_count=len(batches) if isinstance(batches, list) else "-",
                )
            chunks = []
            for hit in batches[0]:
                if not isinstance(hit, dict) or not isinstance(hit.get("entity"), dict):
                    raise invalid_evidence(
                        "invalid_hit_shape",
                        "The search service returned an invalid evidence response.",
                        meeting_id,
                        hit_type=type(hit).__name__,
                    )
                chunk = self._chunk(hit["entity"], meeting_id, preview)
                if hit_primary_key(hit) != chunk.chunk_id:
                    raise invalid_evidence(
                        "hit_id_mismatch",
                        "The search service returned inconsistent evidence IDs.",
                        meeting_id,
                        hit_keys=",".join(sorted(map(str, hit))),
                    )
                if chunk.chunk_id in {item.chunk_id for item in chunks}:
                    raise invalid_evidence(
                        "duplicate_hit_id",
                        "The search service returned inconsistent evidence IDs.",
                        meeting_id,
                    )
                chunks.append(chunk)
            coverage.append({"meeting_id": meeting_id, "returned_chunks": len(chunks)})
            results.extend(chunks)
        self.require_available()
        self._issued.update({chunk.chunk_id: chunk for chunk in results})
        logger.info(
            "retrieval.search_complete session_id=%s meetings=%s chunks=%s pool=%s "
            "embed_ms=%.0f milvus_ms=%.0f duration_ms=%.0f",
            self.scope.session_id,
            len(coverage),
            len(results),
            CANDIDATE_POOL,
            embed_ms,
            milvus_ms,
            (perf_counter() - search_started) * 1000,
        )
        return {
            "chunks": [chunk.model_dump() for chunk in results],
            "coverage": coverage,
            "exhaustive": False,
        }

    @stage("retrieval.context", "retriever")
    def context(self, chunk_id: str, radius: int = 1) -> dict:
        """Expand a previously issued chunk by at most two neighboring chunks on each side."""
        self.require_available()
        target = self._issued.get(chunk_id) if isinstance(chunk_id, str) else None
        if target is None:
            raise EvidenceUnavailable(
                "Search the selected meetings before expanding a returned chunk ID."
            )
        if type(radius) is not int or not 0 <= radius <= 2:
            raise EvidenceUnavailable("Context radius must be between 0 and 2 chunks.")
        low, high = max(0, target.chunk_index - radius), target.chunk_index + radius
        timeout = self._timeout()
        try:
            rows = self.milvus.get_client().query(
                collection_name=self.milvus.settings.collection_name,
                filter=f"{self._filter(target.meeting_id)} and chunk_index >= {low} and chunk_index <= {high}",
                output_fields=OUTPUT_FIELDS,
                limit=high - low + 1,
                consistency_level="Strong",
                timeout=timeout,
            )
        except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
            logger.error(
                "retrieval.context_failed error_type=%s meeting_id=%s",
                type(error).__name__,
                target.meeting_id,
            )
            failure = RetrievalError(
                "The search service could not retrieve surrounding evidence. Retry the request."
            )
            failure.reason = "milvus_context_failed"
            raise failure from None
        if not isinstance(rows, list) or len(rows) > high - low + 1:
            raise invalid_evidence(
                "invalid_context_response",
                "The search service returned invalid surrounding evidence.",
                target.meeting_id,
                response_type=type(rows).__name__,
            )
        preview = self._preview(target.meeting_id)
        chunks = [self._chunk(row, target.meeting_id, preview) for row in rows]
        if (
            len({chunk.chunk_index for chunk in chunks}) != len(chunks)
            or any(not low <= chunk.chunk_index <= high for chunk in chunks)
            or target.chunk_id not in {chunk.chunk_id for chunk in chunks}
        ):
            raise EvidenceUnavailable("The cited chunk is no longer available in this meeting.")
        self.require_available()
        self._issued.update({chunk.chunk_id: chunk for chunk in chunks})
        logger.info(
            "retrieval.context_complete meeting_id=%s chunks=%s", target.meeting_id, len(chunks)
        )
        return {
            "chunks": [
                chunk.model_dump() for chunk in sorted(chunks, key=lambda chunk: chunk.chunk_index)
            ],
            "exhaustive": False,
        }

    def close(self) -> None:
        """Release an owned embedding client while leaving shared storage connections open."""
        if self._owns_embedder and self.embedder is not None:
            self.embedder.close()
            self.embedder = None

    def issued_chunks(self) -> dict[str, EvidenceChunk]:
        """Return validated request-local evidence for answer review without exposing the mutable registry."""
        self.require_available()
        return {key: value.model_copy(deep=True) for key, value in self._issued.items()}
