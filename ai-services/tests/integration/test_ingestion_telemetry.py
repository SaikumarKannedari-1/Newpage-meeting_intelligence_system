"""Verify ingestion traces through real Flask uploads, SQLite jobs and LangGraph nodes offline."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_services.config.embeddings import EmbeddingSettings
from ai_services.ingestion.embeddings import OpenAIEmbedder
from ai_services.observability.context import log_fields
from ai_services.observability.qa_tracing import observation
from tests.integration.test_ingestion_worker import status, upload, worker_for
from tests.unit.test_qa_tracing import telemetry as telemetry  # noqa: PLC0414
from tests.unit.test_section_chunking import IdentityMasker

PREFIX = "langfuse.observation.metadata."


def exported(telemetry):
    """Flush the real SDK to its in-memory exporter and reject private content across the envelope."""
    _, memory, provider = telemetry
    provider.force_flush()
    spans = memory.get_finished_spans()
    serialized = "".join(span.to_json() for span in spans)
    for private in (
        "Synthetic item",
        "Isha",
        "review.txt",
        "sources/",
        "private-",
        "dense_vector",
        "chunk_text",
    ):
        assert private not in serialized
    assert all(not span.events and not span.links for span in spans)
    return spans


def root_span(spans):
    """Find the sole job attempt root in one exported trace."""
    roots = [span for span in spans if span.name == "ingestion.meeting"]
    assert len(roots) == 1
    return roots[0]


def test_upload_to_ready_traces_graph_batches_and_committed_status(app, client, telemetry, caplog):
    """Preserve stage parentage across LangGraph execution and record only approved metadata."""
    session, meeting = upload(client, count=5)
    worker, _, _ = worker_for(app)
    worker.telemetry = telemetry[0]
    assert worker.run(once=True)["status"] == "ready"
    assert status(client, session)["ingestionStatus"] == "ready"
    spans = exported(telemetry)
    root = root_span(spans)
    assert root.parent is None
    assert root.attributes[PREFIX + "meeting_id"] == json.dumps(meeting)
    assert root.attributes[PREFIX + "session_id"] == json.dumps(session)
    assert root.attributes[PREFIX + "ingestion_status"] == '"ready"'
    assert root.attributes[PREFIX + "chunk_count"] == "5"
    assert root.attributes[PREFIX + "verified"] == "true"
    assert root.attributes["session.id"].endswith(":" + session)
    assert len({span.context.trace_id for span in spans}) == 1
    for stage in ("load_and_parse", "prepare_chunks", "embed_and_upsert", "verify", "persist"):
        (node,) = [span for span in spans if span.name == "ingestion." + stage]
        assert node.parent.span_id == root.context.span_id
    preparation = next(span for span in spans if span.name == "ingestion.prepare_chunks")
    assert int(preparation.attributes[PREFIX + "max_chunk_tokens"]) <= 450
    embed_node = next(span for span in spans if span.name == "ingestion.embed_and_upsert")
    for name in ("ingestion.embed", "ingestion.upsert"):
        batches = [span for span in spans if span.name == name]
        assert len(batches) == 3
        assert [int(span.attributes[PREFIX + "batch_chunks"]) for span in batches] == [2, 2, 1]
        assert all(span.parent.span_id == embed_node.context.span_id for span in batches)
    records = [record for record in caplog.records if "ingestion.stage" in record.getMessage()]
    assert records and all(
        record.log_fields["trace_id"] == f"{root.context.trace_id:032x}" for record in records
    )
    assert log_fields.get() is None


@pytest.mark.parametrize("failure", ["embedding", "partial_write", "visibility"])
def test_failed_attempt_retry_has_distinct_trace_and_stable_meeting(
    app, client, telemetry, failure
):
    """Trace failed batches/readback and a fresh successful attempt without duplicating storage IDs."""
    session, meeting = upload(client, count=5)
    worker, milvus, embedder = worker_for(app)
    worker.telemetry = telemetry[0]
    if failure == "embedding":
        embedder.fail_on_call = 2
    elif failure == "partial_write":
        milvus.client.fail_on_write = 2
    else:
        milvus.client.hidden_reads = 100
    assert worker.run(once=True)["status"] == "failed"
    spans = exported(telemetry)
    failed = root_span(spans)
    assert failed.attributes[PREFIX + "ingestion_status"] == '"failed"'
    assert failed.attributes["langfuse.observation.level"] == "ERROR"
    assert failed.attributes[PREFIX + "failed_stage"] == json.dumps(
        "verify" if failure == "visibility" else "embed_and_upsert"
    )
    assert failed.attributes[PREFIX + "error_code"] == json.dumps(
        "embedding_failed" if failure == "embedding" else "index_storage_failed"
    )
    persisted = set(milvus.client.records)
    telemetry[1].clear()
    assert client.post(f"/api/conversations/{session}/files/{meeting}/retry").status_code == 202
    milvus.client.hidden_reads = 0
    assert worker.run(once=True)["status"] == "ready"
    retried = root_span(exported(telemetry))
    assert failed.context.trace_id != retried.context.trace_id
    assert (
        failed.attributes[PREFIX + "job_attempt_id"]
        != retried.attributes[PREFIX + "job_attempt_id"]
    )
    assert failed.attributes[PREFIX + "meeting_id"] == retried.attributes[PREFIX + "meeting_id"]
    assert persisted.issubset(milvus.client.records) and len(milvus.client.records) == 5


def test_cancelled_deleted_meeting_is_not_traced_as_ready(app, client, telemetry, monkeypatch):
    """Reflect the guarded SQLite outcome when deletion wins immediately before final commit."""
    session, _ = upload(client)
    worker, _, _ = worker_for(app)
    worker.telemetry = telemetry[0]
    finish = worker.jobs.finish

    def delete_before_finish(job, **kwargs):
        """Delete the session after verification but before the ready transaction."""
        worker.jobs.store.delete(session)
        return finish(job, **kwargs)

    monkeypatch.setattr(worker.jobs, "finish", delete_before_finish)
    assert worker.run(once=True)["status"] == "cancelled"
    root = root_span(exported(telemetry))
    assert root.attributes[PREFIX + "ingestion_status"] == '"cancelled"'
    assert client.get(f"/api/conversations/{session}/files/status").status_code == 404


def test_parse_failure_exports_stage_without_error_line_or_filename(app, client, telemetry):
    """Record a malformed durable source as a failed parsing stage without exporting its contents."""
    session, _ = upload(client)
    worker, _, _ = worker_for(app)
    worker.telemetry = telemetry[0]
    with worker.jobs.store._connection() as connection:
        key = connection.execute("SELECT source_key FROM meeting").fetchone()[0]
    worker.jobs.store.artifacts.path(key).write_bytes(b"private-malformed-line")
    assert worker.run(once=True)["status"] == "failed"
    root = root_span(exported(telemetry))
    assert root.attributes[PREFIX + "failed_stage"] == '"load_and_parse"'
    assert status(client, session)["ingestionStatus"] == "failed"


@pytest.mark.parametrize("mode", ["disabled", "unavailable", "broken"])
def test_telemetry_failure_or_disabled_mode_never_blocks_ingestion(app, client, telemetry, mode):
    """Preserve ready status while recording nothing for disabled or unavailable telemetry."""
    upload(client)
    worker, _, _ = worker_for(app)
    connection = Mock()
    connection.get_client.return_value = None
    if mode == "broken":
        connection.get_client.side_effect = RuntimeError("private-key")
    worker.telemetry = None if mode == "disabled" else connection
    assert worker.run(once=True)["status"] == "ready"
    assert not exported(telemetry)


def test_idle_poll_and_later_jobs_do_not_reuse_trace_context(app, client, telemetry):
    """Create one trace per claimed meeting, never per idle poll, and clear thread-local context."""
    worker, _, _ = worker_for(app)
    worker.telemetry = telemetry[0]
    assert worker.run(once=True) is None
    assert not exported(telemetry)
    for _ in range(2):
        upload(client)
        assert worker.run(once=True)["status"] == "ready"
    roots = [span for span in exported(telemetry) if span.name == "ingestion.meeting"]
    assert len(roots) == 2 and roots[0].context.trace_id != roots[1].context.trace_id
    assert log_fields.get() is None


def test_actual_embedding_adapter_records_usage_as_ingestion_not_qa(telemetry):
    """Use the real embedding adapter with a mock OpenAI response and exclude vectors and text."""
    transport = Mock()
    transport.embeddings.create.return_value = SimpleNamespace(
        model="text-embedding-3-small",
        usage=SimpleNamespace(total_tokens=7),
        data=[SimpleNamespace(index=0, embedding=[0.01] * 1536)],
    )
    embedder = OpenAIEmbedder(
        EmbeddingSettings.from_config({"OPENAI_API_KEY": "private-key"}), client=transport
    )
    with observation("ingestion.meeting", connection=telemetry[0]):
        assert len(embedder.embed(["private-transcript"])[0]) == 1536
    spans = exported(telemetry)
    (embedding,) = [span for span in spans if span.name == "ingestion.embedding"]
    assert json.loads(embedding.attributes["langfuse.observation.usage_details"]) == {"input": 7}
    assert not any(span.name == "query.embedding" for span in spans)


def test_worker_cli_injects_connection_and_flushes_after_job(app, client, telemetry, monkeypatch):
    """Use the normal CLI boundary to verify telemetry injection and graceful completion cleanup."""
    session, _ = upload(client)
    worker, _, _ = worker_for(app)
    connection = SimpleNamespace(
        get_client=telemetry[0].get_client,
        close=Mock(side_effect=telemetry[2].force_flush),
    )
    app.extensions["langfuse"] = connection

    def factory(*args, **kwargs):
        """Keep the real graph and jobs while replacing only external provider dependencies."""
        assert kwargs["telemetry"] is connection
        worker.telemetry = kwargs["telemetry"]
        return worker

    monkeypatch.setattr("ai_services.ingestion.commands.IngestionWorker", factory)
    result = app.test_cli_runner().invoke(args=["ingestion-worker", "--once"])
    assert result.exit_code == 0, result.output
    connection.close.assert_called_once()
    assert status(client, session)["ingestionStatus"] == "ready"
    assert root_span(exported(telemetry)).attributes[PREFIX + "ingestion_status"] == '"ready"'


def test_manual_indexing_command_traces_without_changing_sqlite_status(
    app, client, telemetry, monkeypatch
):
    """Trace the existing diagnostic command without claiming a pending job or marking it ready."""
    session, meeting = upload(client)
    worker, _, _ = worker_for(app)
    app.extensions["langfuse"] = SimpleNamespace(
        get_client=telemetry[0].get_client,
        close=Mock(side_effect=telemetry[2].force_flush),
    )
    monkeypatch.setattr(
        "ai_services.ingestion.commands.TranscriptIndexer", lambda *args: worker.indexer
    )
    monkeypatch.setattr(
        "ai_services.ingestion.preparation.build_masker", lambda config: IdentityMasker()
    )
    result = app.test_cli_runner().invoke(
        args=["index-transcript", "--session-id", session, "--meeting-id", meeting]
    )
    assert result.exit_code == 0, result.output
    assert status(client, session)["ingestionStatus"] == "pending"
    root = root_span(exported(telemetry))
    assert root.attributes[PREFIX + "manual"] == "true"
    assert root.attributes[PREFIX + "ingestion_status"] == '"verified"'


def test_interrupted_attempt_recovers_in_new_trace(app, client, telemetry):
    """Recover a durable indexing row without reusing the interrupted attempt's trace context."""
    session, _ = upload(client)
    worker, milvus, _ = worker_for(app)
    worker.telemetry = telemetry[0]
    write = milvus.client.upsert

    def interrupt(**kwargs):
        """Leave a partial write and indexing row as a process interruption would."""
        write(**kwargs)
        raise SystemExit("private-interruption")

    milvus.client.upsert = interrupt
    with pytest.raises(SystemExit):
        worker.run(once=True)
    interrupted = root_span(exported(telemetry))
    assert status(client, session)["ingestionStatus"] == "indexing"
    telemetry[1].clear()
    milvus.client.upsert = write
    assert worker.run(once=True)["status"] == "ready"
    recovered = root_span(exported(telemetry))
    assert interrupted.context.trace_id != recovered.context.trace_id
    assert len(milvus.client.records) == 1


def test_export_failure_keeps_ready_status_and_safe_logs(
    app, client, telemetry, monkeypatch, caplog
):
    """Fail the final telemetry transport without changing ingestion or logging its error payload."""
    session, _ = upload(client)
    worker, _, _ = worker_for(app)
    worker.telemetry = telemetry[0]
    monkeypatch.setattr(
        telemetry[1], "export", Mock(side_effect=RuntimeError("private-server-body"))
    )
    assert worker.run(once=True)["status"] == "ready"
    telemetry[2].force_flush()
    assert status(client, session)["ingestionStatus"] == "ready"
    assert "Langfuse export: FAILED" in caplog.text
    assert "private-server-body" not in caplog.text
