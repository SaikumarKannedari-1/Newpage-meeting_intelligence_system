"""Exercise metadata-only tracing through the normal Flask question endpoint."""

from uuid import uuid4

from openai import OpenAIError

from tests.integration.test_meeting_evidence import evidence_setup as evidence_setup  # noqa: PLC0414
from tests.integration.test_qa_api import qa_api as qa_api  # noqa: PLC0414
from tests.integration.test_qa_api import question
from tests.unit.test_qa_tracing import telemetry as telemetry  # noqa: PLC0414


def test_route_traces_real_stages_and_replay(client, app, qa_api, telemetry):
    """Trace the real service/agent/retrieval/review path and avoid model spans on replay."""
    _, _, ids, session, models, _ = qa_api
    connection, memory, provider = telemetry
    app.extensions["qa_service"].telemetry = connection
    identifier = str(uuid4())
    first = question(client, session, ids, request_id=identifier)
    assert first.status_code == 201, first.json
    provider.force_flush()
    spans = memory.get_finished_spans()
    names = {span.name for span in spans}
    assert {
        "meeting.question",
        "qa.agent",
        "qa.draft",
        "qa.review",
        "retrieval.search",
        "answer.validation",
        "exchange.persist",
    } <= names
    assert len({span.context.trace_id for span in spans}) == 1
    serialized = "".join(span.to_json() for span in spans)
    assert session in serialized and identifier in serialized
    assert "What was reviewed?" not in serialized
    assert "Friday was proposed" not in serialized
    assert "test-only-key" not in serialized
    memory.clear()
    second = question(client, session, ids, request_id=identifier)
    assert second.status_code == 200 and len(models) == 1
    provider.force_flush()
    (replay,) = memory.get_finished_spans()
    assert replay.name == "meeting.question"
    assert replay.attributes["langfuse.observation.metadata.replayed"] == "true"


def test_route_failure_never_exports_provider_message(client, app, qa_api, telemetry):
    """Keep the existing HTTP error and retry behavior while recording content-free failure stages."""
    _, _, ids, session, _, control = qa_api
    connection, memory, provider = telemetry
    app.extensions["qa_service"].telemetry = connection

    def fail():
        """Simulate a provider exception containing private payload and credentials."""
        raise OpenAIError("private-provider-key private-transcript")

    def setup(model):
        """Install a synthetic failure on this request's model double."""
        model.before_invoke = fail

    control["setup"] = setup
    response = question(client, session, ids)
    assert response.status_code >= 400
    provider.force_flush()
    spans = memory.get_finished_spans()
    assert any(span.attributes.get("langfuse.observation.level") == "ERROR" for span in spans)
    assert "private-" not in "".join(span.to_json() for span in spans)


def test_rejected_quote_exports_reason_and_code_without_weakening_validation(
    client, app, qa_api, telemetry
):
    """Explain a validation rejection in Langfuse while keeping the unsupported answer blocked."""
    _, _, ids, session, _, control = qa_api
    connection, memory, provider = telemetry
    app.extensions["qa_service"].telemetry = connection

    def corrupt(model):
        """Make the synthetic model submit a quote absent from the retrieved passage."""
        model.corrupt_quote = True

    control["setup"] = corrupt
    response = question(client, session, ids)
    assert response.status_code == 502
    assert response.json["error"]["code"] == "answer_not_verified"
    provider.force_flush()
    spans = memory.get_finished_spans()
    root = next(span for span in spans if span.name == "meeting.question")
    guard = next(span for span in spans if span.name == "answer.validation")
    assert root.parent is None
    assert guard.parent.span_id == root.context.span_id
    assert root.attributes["langfuse.observation.metadata.error_code"] == '"answer_not_verified"'
    for span in (root, guard):
        assert (
            span.attributes["langfuse.observation.metadata.error_reason"] == '"quote_not_verbatim"'
        )
        assert span.attributes["langfuse.observation.status_message"] == "quote_not_verbatim"
    assert not any(span.name == "qa.review" for span in spans)
    assert "Friday was proposed" not in "".join(span.to_json() for span in spans)


def test_recovered_validation_retry_keeps_root_successful(client, app, qa_api, telemetry):
    """Keep a rejected attempt visible without marking the final recovered answer as failed."""
    _, _, ids, session, models, control = qa_api
    connection, memory, provider = telemetry
    app.extensions["qa_service"].telemetry = connection

    def fail_first(model):
        """Corrupt only the first synthetic agent's citation; allow its retry to verify."""
        model.corrupt_quote = len(models) == 1

    control["setup"] = fail_first
    response = question(client, session, ids)
    assert response.status_code == 201, response.json
    assert len(models) == 2
    provider.force_flush()
    spans = memory.get_finished_spans()
    root = next(span for span in spans if span.name == "meeting.question")
    assert root.parent is None
    assert root.attributes.get("langfuse.observation.level") != "ERROR"
    assert "langfuse.observation.metadata.error_code" not in root.attributes
    rejected = [
        span
        for span in spans
        if span.name == "answer.validation"
        and span.attributes.get("langfuse.observation.level") == "ERROR"
    ]
    assert len(rejected) == 1
    assert rejected[0].attributes["langfuse.observation.status_message"] == "quote_not_verbatim"
