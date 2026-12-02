"""Verify real SDK span hierarchy and privacy without sockets or provider calls."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import Event, ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from opentelemetry.trace import Status, StatusCode

from ai_services.observability.qa_tracing import (
    MetadataOnlyExporter,
    annotate,
    approved_span,
    generation_usage,
    observation,
)


@pytest.fixture
def telemetry():
    """Use the actual pinned SDK with an in-memory final exporter and no HTTP calls."""
    memory = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource({}), shutdown_on_exit=False)
    # SDK batch exporter stays in memory; this processor also checks final export sanitization.
    client = Langfuse(
        public_key="test-" + uuid4().hex,
        secret_key="private-key",
        base_url="http://127.0.0.1:1",
        tracer_provider=provider,
        span_exporter=MetadataOnlyExporter(memory),
        should_export_span=approved_span,
    )
    connection = SimpleNamespace(get_client=lambda: client)
    yield connection, memory, provider
    client.shutdown()


def test_real_sdk_hierarchy_usage_and_exception_privacy(telemetry):
    """Keep timings, parent IDs and reported usage while excluding every content surface."""
    connection, memory, provider = telemetry
    session = str(uuid4())
    with observation(
        "meeting.question",
        connection=connection,
        metadata={"session_id": session, "question": "private-question"},
    ):
        with observation("qa.draft", kind="generation") as span:
            generation_usage(
                SimpleNamespace(usage_metadata={"input_tokens": 12, "output_tokens": 3}),
                "gpt-4o-mini",
            )
            span.update(
                input="private-question",
                output="private-answer",
                metadata={"transcript": "private-transcript"},
            )
        with pytest.raises(ValueError), observation("retrieval.search", kind="retriever"):
            raise ValueError("private-credential")
        annotate(claims=1)
    provider.force_flush()
    spans = memory.get_finished_spans()
    assert len(spans) == 3
    root = next(span for span in spans if span.name == "meeting.question")
    assert root.parent is None
    assert root.attributes["session.id"] == session
    generation = next(span for span in spans if span.name == "qa.draft")
    assert generation.parent.span_id == root.context.span_id
    assert generation.context.trace_id == root.context.trace_id
    assert json.loads(generation.attributes["langfuse.observation.usage_details"]) == {
        "input": 12,
        "output": 3,
    }
    serialized = "".join(span.to_json() for span in spans)
    assert session in serialized
    assert "private-" not in serialized
    assert all(
        not span.events and not span.links and not span.instrumentation_scope.attributes
        for span in spans
    )


def test_final_exporter_strips_events_status_scope_and_resource():
    """Remove data from the whole OTLP envelope, including attributes outside SDK masking."""
    memory = InMemorySpanExporter()
    exporter = MetadataOnlyExporter(memory)
    span = ReadableSpan(
        "qa.draft",
        attributes={"langfuse.observation.metadata.managed": "true", "secret": "private-text"},
        resource=Resource({"private": "private-resource"}),
        events=[Event("private-event", attributes={"exception.message": "private-error"})],
        status=Status(StatusCode.ERROR, "private-status"),
        instrumentation_scope=InstrumentationScope(
            "private-scope", attributes={"key": "private-key"}
        ),
    )
    assert exporter.export([span]) == SpanExportResult.SUCCESS
    (clean,) = memory.get_finished_spans()
    assert "private" not in clean.to_json()
    assert exporter.export([ReadableSpan("unknown")]) == SpanExportResult.SUCCESS
    assert len(memory.get_finished_spans()) == 1


def test_disabled_and_broken_telemetry_preserve_application_result():
    """Telemetry failures never replace an answer or manufacture spans outside Q&A."""
    broken = Mock()
    broken.get_client.side_effect = RuntimeError("private-key")
    for connection in (None, SimpleNamespace(get_client=lambda: None), broken):
        with observation("meeting.question", connection=connection), observation("qa.draft"):
            annotate(claims=2)
    delegate = Mock()
    delegate.export.side_effect = RuntimeError("private-body")
    span = ReadableSpan("qa.draft", attributes={"langfuse.observation.metadata.managed": "true"})
    assert MetadataOnlyExporter(delegate).export([span]) == SpanExportResult.FAILURE


def test_concurrent_requests_do_not_share_parents(telemetry):
    """Keep worker-thread observations in independent traces and reset context afterward."""
    connection, memory, provider = telemetry

    def request(_index):
        """Create one synthetic question and one child in a worker thread."""
        with (
            observation("meeting.question", connection=connection),
            observation("qa.agent", kind="agent"),
        ):
            pass

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(request, range(8)))
    with observation("qa.draft"):
        pass
    provider.force_flush()
    spans = memory.get_finished_spans()
    assert len(spans) == 16
    roots = [span for span in spans if span.name == "meeting.question"]
    assert len({span.context.trace_id for span in roots}) == 8


@pytest.mark.parametrize(
    "reason,expected",
    [("quote_not_verbatim", "quote_not_verbatim"), ("private-error-reason", "unclassified_error")],
)
def test_safe_rejection_reason_survives_export_without_exception_content(
    telemetry, reason, expected
):
    """Export only known reason codes and never arbitrary exception reasons, messages or events."""
    connection, memory, provider = telemetry
    error = ValueError("private-transcript private-key")
    error.reason = reason
    with (
        pytest.raises(ValueError),
        observation("meeting.question", connection=connection),
        observation("answer.validation", kind="guardrail"),
    ):
        raise error
    provider.force_flush()
    spans = memory.get_finished_spans()
    assert len(spans) == 2
    for span in spans:
        assert span.attributes["langfuse.observation.metadata.error_reason"] == json.dumps(expected)
        assert span.attributes["langfuse.observation.status_message"] == expected
    assert "private-" not in "".join(span.to_json() for span in spans)
