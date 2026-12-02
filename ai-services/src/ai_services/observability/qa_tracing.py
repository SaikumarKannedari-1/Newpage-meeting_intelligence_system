"""Export explicitly approved Q&A and ingestion timings without application content."""

# SDK failures must remain nonfatal and their exception strings may contain private data.
# ruff: noqa: BLE001, S110

import json
import logging
import re
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from uuid import UUID, uuid4

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import Status

from ai_services.observability.context import bound_log_fields

logger = logging.getLogger(__name__)
NAMES = {
    "meeting.question",
    "qa.agent",
    "qa.draft",
    "qa.review",
    "answer.validation",
    "retrieval.search",
    "retrieval.context",
    "exchange.persist",
    "query.embedding",
    "ingestion.meeting",
    "ingestion.load_and_parse",
    "ingestion.prepare_chunks",
    "ingestion.embed_and_upsert",
    "ingestion.verify",
    "ingestion.embed",
    "ingestion.embedding",
    "ingestion.upsert",
    "ingestion.persist",
}
_active = ContextVar("qa_observation", default=None)
_pipeline = ContextVar("meeting_trace_pipeline", default=None)
PREFIX = "langfuse.observation.metadata."
ERROR_REASONS = frozenset(
    {
        "unclassified_error",
        "quote_not_verbatim",
        "review_claim_unsupported",
        "review_index_mismatch",
        "review_malformed_response",
        "review_schema_violation",
        "review_provider_error",
        "ambiguous_speaker_alias",
        "speaker_marker_not_cited",
        "citation_not_in_retrieved_evidence",
        "no_supported_observation",
        "chunk_not_retrieved",
        "turn_not_in_chunk",
        "passage_unresolved",
        "invalid_tool_response",
        "inconsistent_tool_call_ids",
        "unavailable_tool",
        "invalid_structured_output",
        "unexpected_error",
        "milvus_search_failed",
        "milvus_context_failed",
        "invalid_response_shape",
        "invalid_hit_shape",
        "hit_id_mismatch",
        "duplicate_hit_id",
        "invalid_context_response",
        "tool_call_limit",
        "model_call_limit",
        "absence_claim_from_partial_search",
        "context_budget_exceeded",
        "cited_meeting_unavailable",
        "cited_turn_unavailable",
    }
)
QA_ERROR_CODES = frozenset(
    {
        "qa_not_configured",
        "qa_budget_exceeded",
        "evidence_unavailable",
        "answer_not_verified",
        "answer_service_unavailable",
        "retrieval_unavailable",
        "embedding_unavailable",
        "privacy_unavailable",
        "storage_unavailable",
        "qa_unavailable",
    }
)


def safe_metadata(values):
    """Allow only canonical identifiers, bounded counters and fixed status values."""
    result = {}
    for key, value in values.items():
        if key in {
            "session_id",
            "exchange_id",
            "tenant_id",
            "request_id",
            "meeting_id",
            "job_attempt_id",
        }:
            try:
                result[key] = str(UUID(str(value)))
            except (ValueError, TypeError, AttributeError):
                pass
        elif key in {
            "meetings",
            "claims",
            "input_tokens",
            "output_tokens",
            "cached_tokens",
            "turn_count",
            "chunk_count",
            "token_total",
            "max_chunk_tokens",
            "batch_index",
            "batch_chunks",
        }:
            if type(value) is int and 0 <= value <= 10**9:
                result[key] = value
        elif (
            key in {"managed", "replayed", "failed", "verified", "manual"}
            and type(value) is bool
            or key == "answer_status"
            and isinstance(value, str)
            and value in {"answered", "insufficient_evidence"}
            or key == "ingestion_status"
            and isinstance(value, str)
            and value in {"indexing", "ready", "failed", "cancelled", "verified"}
            or key == "error_code"
            and isinstance(value, str)
            and value
            in {
                "embedding_failed",
                "index_storage_failed",
                "privacy_failed",
                "invalid_transcript",
                "preparation_failed",
                "indexing_failed",
            }
            | QA_ERROR_CODES
            or key == "error_reason"
            and isinstance(value, str)
            and value in ERROR_REASONS
            or key == "failed_stage"
            and isinstance(value, str)
            and value
            in {
                "claimed",
                "load_and_parse",
                "prepare_chunks",
                "embed_and_upsert",
                "verify",
                "persist",
            }
        ):
            result[key] = value
    return result


def approved_span(span):
    """Reject observations outside the application's explicit instrumentation boundary."""
    return (
        getattr(span, "name", None) in NAMES
        and (span.attributes or {}).get(PREFIX + "managed") == "true"
    )


def sanitized_span(span):
    """Rebuild the complete exported span, removing events, resources and SDK scope secrets."""
    attributes = {}
    for key, value in (span.attributes or {}).items():
        if key == "session.id" and isinstance(value, str):
            try:
                parts = value.split(":")
                if 1 <= len(parts) <= 2 and all(str(UUID(part)) == part for part in parts):
                    attributes[key] = value
            except ValueError:
                pass
        elif key.startswith(PREFIX):
            try:
                safe = safe_metadata({key[len(PREFIX) :]: json.loads(value)})
            except (ValueError, TypeError):
                continue
            attributes.update({PREFIX + name: json.dumps(item) for name, item in safe.items()})
        elif (
            key == "langfuse.observation.type"
            and value in {"span", "agent", "generation", "retriever", "guardrail", "embedding"}
            or key == "langfuse.observation.level"
            and value in {"DEFAULT", "ERROR"}
            or key == "langfuse.internal.as_root"
            and type(value) is bool
            or key == "langfuse.environment"
            and isinstance(value, str)
            and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", value)
        ):
            attributes[key] = value
        elif key == "langfuse.observation.model.name" and isinstance(value, str):
            if re.fullmatch(r"(?:gpt-[a-z0-9.-]+|o[1-9][a-z0-9.-]*|text-embedding-3-small)", value):
                attributes[key] = value
        elif (
            key == "langfuse.observation.status_message"
            and isinstance(value, str)
            and value in ERROR_REASONS
        ):
            attributes[key] = value
        elif key == "langfuse.observation.usage_details":
            try:
                usage = json.loads(value)
                if isinstance(usage, dict):
                    attributes[key] = json.dumps(
                        {
                            name: count
                            for name, count in usage.items()
                            if name in {"input", "output"}
                            and type(count) is int
                            and 0 <= count <= 10**9
                        }
                    )
            except (ValueError, TypeError):
                pass
    return ReadableSpan(
        name=span.name,
        context=span.context,
        # The SDK synthesizes an unexported parent when only a trace ID is supplied.
        # Application roots start independent traces, so that phantom parent must be cleared.
        parent=None if span.name in {"meeting.question", "ingestion.meeting"} else span.parent,
        resource=Resource({"service.name": "meeting-intelligence-ai-services"}),
        attributes=attributes,
        status=Status(span.status.status_code),
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=InstrumentationScope("langfuse-sdk", "5.3.0"),
    )


class MetadataOnlyExporter(SpanExporter):
    """Apply the final privacy boundary immediately before the transport exporter."""

    def __init__(self, delegate):
        """Own an exporter whose transport credentials never become span attributes."""
        self.delegate = delegate

    def export(self, spans):
        """Discard unknown spans and contain transport errors without response-body logging."""
        try:
            clean = [sanitized_span(span) for span in spans if approved_span(span)]
            return self.delegate.export(clean) if clean else SpanExportResult.SUCCESS
        except Exception:
            logger.warning("Langfuse export: FAILED reason=transport_or_serialization")
            return SpanExportResult.FAILURE

    def shutdown(self):
        """Release the owned transport through the existing bounded lifecycle."""
        self.delegate.shutdown()

    def force_flush(self, timeout_millis=30000):
        """Forward the provider's bounded flush request."""
        return self.delegate.force_flush(timeout_millis)


def annotate(**metadata):
    """Attach approved counters to the current observation without reading payloads."""
    active = _active.get()
    if active:
        try:
            options = {"metadata": safe_metadata(metadata)}
            if metadata.get("failed") is True:
                options["level"] = "ERROR"
            active.update(**options)
        except Exception:
            pass


def record_failure(error, *, error_code=None):
    """Record an allowlisted reason instead of exporting an exception string or private payload."""
    reason = getattr(error, "reason", None)
    if not isinstance(reason, str) or reason not in ERROR_REASONS:
        reason = "unclassified_error"
    annotate(failed=True, error_reason=reason, error_code=error_code)
    active = _active.get()
    if active:
        try:
            active.update(status_message=reason)
        except Exception:
            pass


@contextmanager
def observation(name, *, connection=None, metadata=None, kind="span"):
    """Create explicit parentage without automatic input/output or exception capture."""
    parent = _active.get()
    pipeline = "ingestion" if name == "ingestion.meeting" else _pipeline.get()
    if name == "query.embedding" and pipeline == "ingestion":
        name = "ingestion.embedding"
    span = None
    trace_id = uuid4().hex if connection is not None else None
    try:
        owner = connection.get_client() if connection is not None else parent
        if owner is not None:
            options = {
                "name": name,
                "as_type": kind,
                "metadata": safe_metadata({"managed": True, **(metadata or {})}),
            }
            if trace_id:
                options["trace_context"] = {"trace_id": trace_id}
            group = nullcontext()
            if trace_id and options["metadata"].get("session_id"):
                from langfuse import propagate_attributes

                identifiers = options["metadata"]
                session = ":".join(
                    identifiers[key] for key in ("tenant_id", "session_id") if key in identifiers
                )
                group = propagate_attributes(session_id=session)
            # Propagation applies only during creation; no automatic capture surrounds user code.
            with group:
                span = owner.start_observation(**options)
    except Exception:
        pass
    token = _active.set(span)
    pipeline_token = _pipeline.set(pipeline)
    try:
        with bound_log_fields(**({"trace_id": trace_id} if span and trace_id else {})):
            yield span
    except BaseException as error:
        record_failure(error)
        raise
    finally:
        _active.reset(token)
        _pipeline.reset(pipeline_token)
        if span:
            try:
                span.end()
            except Exception:
                pass


def stage(name, kind="span"):
    """Decorate a synchronous stage without inspecting its arguments or result."""

    def decorate(function):
        """Preserve the decorated function's documentation and signature."""

        @wraps(function)
        def wrapped(*args, **kwargs):
            """Measure one stage only when an application root is active."""
            with observation(name, kind=kind):
                return function(*args, **kwargs)

        return wrapped

    return decorate


def generation_usage(response, model):
    """Record provider-reported token counts without storing messages or response metadata."""
    active = _active.get()
    usage = getattr(response, "usage_metadata", None)
    if active and isinstance(usage, dict):
        counts = safe_metadata(
            {key: usage.get(key) for key in ("input_tokens", "output_tokens", "cached_tokens")}
        )
        try:
            active.update(
                model=model,
                usage_details={
                    key.removesuffix("_tokens"): value
                    for key, value in counts.items()
                    if key in {"input_tokens", "output_tokens"}
                },
            )
        except Exception:
            pass


def embedding_usage(model, tokens):
    """Record embedding usage only while an explicitly managed application stage is active."""
    active = _active.get()
    if active and type(tokens) is int and 0 <= tokens <= 10**9:
        try:
            active.update(model=model, usage_details={"input": tokens})
        except Exception:
            pass
