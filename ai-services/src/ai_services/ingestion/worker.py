"""Process SQLite ingestion jobs in a single explicitly launched, restart-safe local worker."""

import fcntl
import logging
from collections.abc import Callable
from contextlib import contextmanager
from threading import Event
from time import perf_counter

from langsmith import tracing_context
from werkzeug.exceptions import BadRequest

from ai_services.config.embeddings import IngestionConfigurationError
from ai_services.config.milvus import MilvusConfigurationError
from ai_services.config.milvus_validation import MilvusSchemaMismatch
from ai_services.guardrails.privacy import PrivacyError, build_masker
from ai_services.ingestion.embeddings import EmbeddingError
from ai_services.ingestion.indexing import MeetingUnavailableError, TranscriptIndexer
from ai_services.ingestion.preparation import PreparationError
from ai_services.observability.diagnostics import log_failure
from ai_services.storage.ingestion_jobs import IngestionJobs
from ai_services.storage.milvus import MilvusUnavailableError
from ai_services.storage.transcript_chunks import ChunkStorageError
from ai_services.workflows.ingestion import IngestionContext, compile_ingestion_graph

logger = logging.getLogger(__name__)


class WorkerAlreadyRunning(RuntimeError):
    """Reject a second worker instead of recovering another process's in-flight jobs."""


@contextmanager
def worker_lock(store):
    """Hold a per-database/tenant OS lock that is automatically released on process exit or crash."""
    folder = store.artifacts.root / "locks"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = folder / f"{store.tenant_id}.lock"
    with path.open("a", encoding="utf-8") as handle:
        path.chmod(0o600)
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise WorkerAlreadyRunning(
                "An ingestion worker is already running for this database and tenant."
            ) from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def failure_details(error: Exception) -> dict:
    """Map known safe adapter errors to public diagnostics and hide unknown exception contents."""
    if isinstance(error, EmbeddingError):
        return {"code": "embedding_failed", "message": str(error)}
    if isinstance(error, (ChunkStorageError, MilvusUnavailableError)):
        return {"code": "index_storage_failed", "message": str(error)}
    if isinstance(error, PrivacyError):
        return {"code": "privacy_failed", "message": str(error)}
    if isinstance(error, BadRequest):
        return {"code": "invalid_transcript", "message": error.description}
    if isinstance(
        error,
        (
            IngestionConfigurationError,
            MilvusConfigurationError,
            MilvusSchemaMismatch,
            PreparationError,
        ),
    ):
        return {"code": "preparation_failed", "message": str(error)}
    return {
        "code": "indexing_failed",
        "message": "Transcript indexing could not finish. Retry this transcript; check backend worker logs if it fails again.",
    }


class IngestionWorker:
    """Reuse one graph, tokenizer, masker and provider adapter across sequential durable jobs."""

    def __init__(self, store, config, milvus, *, indexer=None, masker=None):
        """Initialize local dependencies only; constructing Flask never creates this worker."""
        self.jobs = IngestionJobs(store)
        self.indexer = indexer if indexer is not None else TranscriptIndexer(config, milvus)
        self.masker = masker if masker is not None else build_masker(config)
        self.graph = compile_ingestion_graph()

    def process_next(self) -> dict | None:
        """Claim and execute one pending meeting while the caller holds the exclusive worker lock."""
        job = self.jobs.claim()
        if job is None:
            return None
        context = IngestionContext(job, self.jobs, self.indexer, self.masker)
        started = perf_counter()
        logger.info(
            "Ingestion job: INDEXING meeting_id=%s session_id=%s tenant_id=%s",
            job.meeting_id,
            job.sessionid,
            job.tenantid,
        )
        try:
            # Graph state contains IDs/counts only, and implicit external tracing is disabled.
            with tracing_context(enabled=False):
                result = self.graph.invoke(
                    {
                        "tenantid": job.tenantid,
                        "sessionid": job.sessionid,
                        "meeting_id": job.meeting_id,
                        "verified": False,
                    },
                    context=context,
                )
            if not result.get("verified"):
                raise RuntimeError("Ingestion graph did not verify its writes")
            ready = self.jobs.finish(job)
            logger.info(
                "Ingestion job: %s meeting_id=%s chunks=%s duration_ms=%.2f",
                "READY" if ready else "CANCELLED",
                job.meeting_id,
                result["chunk_count"],
                (perf_counter() - started) * 1000,
            )
            return {
                "meetingId": job.meeting_id,
                "status": "ready" if ready else "cancelled",
                "chunkCount": result["chunk_count"],
            }
        except MeetingUnavailableError:
            logger.info("Ingestion job: CANCELLED meeting_id=%s", job.meeting_id)
            return {"meetingId": job.meeting_id, "status": "cancelled"}
        except Exception as error:  # noqa: BLE001 - terminal job failures must be durable and never log source text.
            log_failure(
                logger,
                "ingestion.job_failed",
                error,
                meeting_id=job.meeting_id,
                session_id=job.sessionid,
                stage=context.stage,
                duration_ms=f"{(perf_counter() - started) * 1000:.2f}",
                public_error_code=failure_details(error)["code"],
            )
            failed = self.jobs.finish(job, error=failure_details(error))
            return {"meetingId": job.meeting_id, "status": "failed" if failed else "cancelled"}
        finally:
            context.turns.clear()
            context.chunks.clear()
            context.filename = ""

    def run(
        self,
        *,
        once: bool = False,
        poll_interval: float = 1,
        stop: Event | None = None,
        on_started: Callable[[], None] | None = None,
    ) -> dict | None:
        """Recover work, notify an optional supervisor after ownership, then process pending meetings."""
        stop = stop if stop is not None else Event()
        with worker_lock(self.jobs.store):
            recovered = self.jobs.recover()
            logger.info("Ingestion worker: STARTED recovered_jobs=%s", recovered)
            if on_started is not None:
                on_started()
            while not stop.is_set():
                result = self.process_next()
                if once:
                    return result
                if result is None:
                    stop.wait(poll_interval)
        return None

    def close(self) -> None:
        """Release worker-owned embedding resources after shutdown without dropping indexed data."""
        self.indexer.close()
