"""Orchestrate transcript ingestion with ID-only graph state and ephemeral per-job runtime context."""

import logging
from dataclasses import dataclass, field
from functools import wraps
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from ai_services.guardrails.privacy import TextMasker
from ai_services.ingestion.chunking import PreparedChunk, prepare_chunks
from ai_services.ingestion.indexing import TranscriptIndexer
from ai_services.ingestion.preparation import load_meeting_turns
from ai_services.observability.diagnostics import operation
from ai_services.observability.qa_tracing import annotate, observation
from ai_services.storage.ingestion_jobs import IngestionJob, IngestionJobs

logger = logging.getLogger(__name__)


class IngestionState(TypedDict, total=False):
    """Contain only scoped IDs, progress counts and verification outcome, never clients or text."""

    tenantid: str
    sessionid: str
    meeting_id: str
    turn_count: int
    chunk_count: int
    verified: bool


@dataclass(repr=False)
class IngestionContext:
    """Keep clients and temporary source/chunk data outside graph state and checkpoint persistence."""

    job: IngestionJob
    jobs: IngestionJobs
    indexer: TranscriptIndexer
    masker: TextMasker
    turns: list[dict] = field(default_factory=list)
    filename: str = ""
    chunks: list[PreparedChunk] = field(default_factory=list)
    stage: str = "claimed"

    def ensure_active(self) -> None:
        """Require this job to remain active and indexing between every provider operation."""
        self.jobs.ensure_indexing(self.job)


def instrument_node(name: str, callback):
    """Log and trace each stage without exporting graph state, arguments or results."""

    @wraps(callback)
    def run(state: IngestionState, runtime: Runtime[IngestionContext]) -> dict:
        """Execute a timed node while recording the last stage for durable job failure diagnostics."""
        context = runtime.context
        context.stage = name
        with (
            observation("ingestion." + name),
            operation(logger, "ingestion.stage", stage=name, meeting_id=context.job.meeting_id),
        ):
            result = callback(state, runtime)
            annotate(
                **{
                    key: result[key]
                    for key in ("turn_count", "chunk_count", "verified")
                    if key in result
                }
            )
            return result

    return run


def compile_ingestion_graph():
    """Compile once per worker, with no checkpointer or persistent payload/client state."""

    def load_and_parse(state: IngestionState, runtime: Runtime[IngestionContext]) -> dict:
        """Read and parse the original from scoped durable storage without holding SQLite open."""
        context = runtime.context
        context.ensure_active()
        context.turns, context.filename = load_meeting_turns(
            context.jobs.store, context.job.sessionid, context.job.meeting_id
        )
        return {"turn_count": len(context.turns)}

    def prepare(state: IngestionState, runtime: Runtime[IngestionContext]) -> dict:
        """Apply local PII policy and section-aware chunking, returning only a count to graph state."""
        context = runtime.context
        context.ensure_active()
        context.chunks = prepare_chunks(
            context.turns,
            meeting_id=context.job.meeting_id,
            tenantid=context.job.tenantid,
            sessionid=context.job.sessionid,
            source_filename=context.filename,
            masker=context.masker,
            encoding=context.indexer.encoding,
        )
        logger.info(
            "ingestion.chunks_prepared meeting_id=%s chunks=%s token_total=%s max_chunk_tokens=%s pii_policy=mask",
            context.job.meeting_id,
            len(context.chunks),
            sum(chunk.meta_data["token_count"] for chunk in context.chunks),
            max((chunk.meta_data["token_count"] for chunk in context.chunks), default=0),
        )
        annotate(
            chunk_count=len(context.chunks),
            token_total=sum(chunk.meta_data["token_count"] for chunk in context.chunks),
            max_chunk_tokens=max(
                (chunk.meta_data["token_count"] for chunk in context.chunks), default=0
            ),
        )
        context.turns = []
        context.filename = ""
        return {"chunk_count": len(context.chunks)}

    def embed_and_upsert(state: IngestionState, runtime: Runtime[IngestionContext]) -> dict:
        """Write protected chunks in bounded batches without adding raw vectors to state or context."""
        context = runtime.context
        context.indexer.embed_and_upsert(context.chunks, ensure_active=context.ensure_active)
        return {"verified": False}

    def verify(state: IngestionState, runtime: Runtime[IngestionContext]) -> dict:
        """Require exact scoped readback and discard transient chunks before graph completion."""
        context = runtime.context
        result = context.indexer.verify(context.chunks, ensure_active=context.ensure_active)
        context.chunks = []
        return {"verified": result.verified}

    graph = StateGraph(IngestionState, context_schema=IngestionContext)
    graph.add_node("load_and_parse", instrument_node("load_and_parse", load_and_parse))
    graph.add_node("prepare_chunks", instrument_node("prepare_chunks", prepare))
    graph.add_node("embed_and_upsert", instrument_node("embed_and_upsert", embed_and_upsert))
    graph.add_node("verify", instrument_node("verify", verify))
    graph.add_edge(START, "load_and_parse")
    graph.add_edge("load_and_parse", "prepare_chunks")
    graph.add_edge("prepare_chunks", "embed_and_upsert")
    graph.add_edge("embed_and_upsert", "verify")
    graph.add_edge("verify", END)
    return graph.compile(name="transcript_ingestion")
