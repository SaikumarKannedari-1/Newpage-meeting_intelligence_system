"""Verify HTTP uploads, durable LangGraph jobs, scoped retries and restart-safe single-worker ownership."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from uuid import uuid4

import pytest

from ai_services.app import create_app
from ai_services.ingestion.worker import IngestionWorker, WorkerAlreadyRunning, worker_lock
from ai_services.storage.ingestion_jobs import IngestionJobs
from ai_services.workflows.ingestion import compile_ingestion_graph
from tests.fakes_indexing import FakeEmbedder, FakeMilvus
from tests.integration.test_durable_uploads import send
from tests.unit.test_section_chunking import IdentityMasker


def upload(client, *, count=1):
    """Persist one synthetic source before any chat message using the normal upload route."""
    session = str(uuid4())
    text = "\n".join(
        f"## Topic {index}\n[00:01] Isha: Synthetic item {index}." for index in range(count)
    )
    response = send(client, session, [{"id": str(uuid4()), "content": text.encode()}])
    assert response.status_code == 201
    return session, response.json["files"][0]["id"]


def worker_for(app):
    """Build real SQLite/LangGraph orchestration with only external providers and PII replaced by doubles."""
    from ai_services.ingestion.indexing import TranscriptIndexer

    milvus, embedder = FakeMilvus(), FakeEmbedder()
    config = {
        **app.config,
        "OPENAI_API_KEY": "test-only-key",
        "EMBEDDING_BATCH_SIZE": 2,
        "MILVUS_VERIFY_ATTEMPTS": 2,
        "MILVUS_VERIFY_INTERVAL": 0,
    }
    indexer = TranscriptIndexer(config, milvus, embedder=embedder)
    return (
        IngestionWorker(
            app.extensions["conversation_store"],
            config,
            milvus,
            indexer=indexer,
            masker=IdentityMasker(),
        ),
        milvus,
        embedder,
    )


def status(client, session):
    """Read the scoped lightweight status endpoint through Flask's normal HTTP dispatcher."""
    response = client.get(f"/api/conversations/{session}/files/status")
    assert response.status_code == 200
    return response.json["files"][0]


def test_upload_graph_verification_and_ready_status_create_no_chat_rows(app, client):
    """Complete one short transcript, exposing ready only after every expected chunk is readable."""
    session, meeting = upload(client)
    assert status(client, session)["ingestionStatus"] == "pending"
    worker, milvus, embedder = worker_for(app)
    original = embedder.embed

    def assert_indexing(texts):
        """Observe the committed indexing state during a simulated network request."""
        assert status(client, session)["ingestionStatus"] == "indexing"
        return original(texts)

    embedder.embed = assert_indexing
    result = worker.run(once=True)
    assert result == {"meetingId": meeting, "status": "ready", "chunkCount": 1}
    item = status(client, session)
    assert item["ingestionStatus"] == "ready" and item["searchStatus"] == "indexed"
    assert item["ingestionError"] is None
    assert len(milvus.client.records) == 1
    assert milvus.client.queries
    store = app.extensions["conversation_store"]
    with store._connection() as connection:
        row = connection.execute("SELECT * FROM meeting").fetchone()
        assert row["updated_by"] == "ingestion-worker"
        assert row["updated_date"] > row["created_date"]
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
    assert (
        client.get(f"/api/conversations/{session}/files/{meeting}").json["searchStatus"]
        == "indexed"
    )


@pytest.mark.parametrize("failure", ["embedding", "partial_write", "visibility"])
def test_failure_is_durable_and_explicit_retry_reuses_source_and_chunk_ids(app, client, failure):
    """Recover failed/partially committed work through failed→pending→indexing→ready without new attachments."""
    session, meeting = upload(client, count=5)
    worker, milvus, embedder = worker_for(app)
    if failure == "embedding":
        embedder.fail_on_call = 2
    elif failure == "partial_write":
        milvus.client.fail_on_write = 2
    else:
        milvus.client.hidden_reads = 100
    assert worker.run(once=True)["status"] == "failed"
    failed = status(client, session)
    assert failed["ingestionStatus"] == "failed" and failed["ingestionError"]["message"]
    assert "private-provider-details" not in str(failed)
    persisted = set(milvus.client.records)
    store = app.extensions["conversation_store"]
    reopened = create_app({"TESTING": True, "DATABASE_URL": app.config["DATABASE_URL"]})
    try:
        assert status(reopened.test_client(), session) == failed
    finally:
        reopened.extensions["conversation_store"].engine.dispose()
    retry = client.post(f"/api/conversations/{session}/files/{meeting}/retry")
    assert retry.status_code == 202
    assert retry.json["file"]["ingestionStatus"] == "pending"
    assert retry.json["file"]["ingestionError"] is None
    milvus.client.hidden_reads = 0
    assert worker.run(once=True)["status"] == "ready"
    assert persisted.issubset(milvus.client.records)
    assert len(milvus.client.records) == 5
    assert status(client, session)["ingestionError"] is None
    with store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
        assert connection.execute("SELECT meeting_id FROM meeting").fetchone()[0] == meeting


def test_worker_compiles_graph_once_and_recovers_interrupted_jobs(app, client, monkeypatch):
    """Replay interrupted indexing using the original meeting ID and one graph across multiple jobs."""
    session, meeting = upload(client)
    compile_spy = Mock(wraps=compile_ingestion_graph)
    monkeypatch.setattr("ai_services.ingestion.worker.compile_ingestion_graph", compile_spy)
    jobs = IngestionJobs(app.extensions["conversation_store"])
    claimed = jobs.claim()
    assert claimed.meeting_id == meeting
    assert status(client, session)["ingestionStatus"] == "indexing"
    worker, _, _ = worker_for(app)
    assert worker.run(once=True)["status"] == "ready"
    upload(client)
    assert worker.run(once=True)["status"] == "ready"
    compile_spy.assert_called_once()
    assert worker.graph.checkpointer is None
    assert set(worker.graph.get_graph().nodes) == {
        "__start__",
        "load_and_parse",
        "prepare_chunks",
        "embed_and_upsert",
        "verify",
        "__end__",
    }


def test_second_worker_cannot_recover_live_work_and_claims_are_atomic(app, client):
    """Reject duplicate process ownership and claim a pending row exactly once across independent pools."""
    session, _ = upload(client)
    store = app.extensions["conversation_store"]
    other = create_app({"TESTING": True, "DATABASE_URL": app.config["DATABASE_URL"]})
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            claims = list(
                executor.map(
                    IngestionJobs.claim,
                    [IngestionJobs(store), IngestionJobs(other.extensions["conversation_store"])],
                )
            )
        assert sum(job is not None for job in claims) == 1
        worker, _, _ = worker_for(app)
        with worker_lock(store), pytest.raises(WorkerAlreadyRunning):
            worker.run(once=True)
        assert status(client, session)["ingestionStatus"] == "indexing"
    finally:
        other.extensions["conversation_store"].engine.dispose()


@pytest.mark.parametrize("moment", ["embedding", "verification", "finish"])
def test_deleted_meeting_never_returns_to_ready(app, client, moment, monkeypatch):
    """Guard deletion during provider calls and the final race before the conditional ready commit."""
    session, meeting = upload(client)
    worker, milvus, embedder = worker_for(app)
    store = app.extensions["conversation_store"]
    if moment == "embedding":
        operation = embedder.embed

        def delete_after_embedding(texts):
            """Commit deletion without an outstanding SQLite network-spanning transaction."""
            vectors = operation(texts)
            store.delete(session)
            return vectors

        embedder.embed = delete_after_embedding
    elif moment == "verification":
        operation = milvus.client.query

        def delete_after_query(**kwargs):
            """Simulate a deletion while readback is in flight."""
            rows = operation(**kwargs)
            store.delete(session)
            return rows

        milvus.client.query = delete_after_query
    else:
        operation = worker.jobs.finish

        def delete_before_commit(job, **kwargs):
            """Delete between verified completion and the guarded final status transaction."""
            store.delete(session)
            return operation(job, **kwargs)

        monkeypatch.setattr(worker.jobs, "finish", delete_before_commit)
    assert worker.run(once=True)["status"] == "cancelled"
    assert client.get(f"/api/conversations/{session}/files/status").status_code == 404
    assert client.post(f"/api/conversations/{session}/files/{meeting}/retry").status_code == 404
    with store._connection() as connection:
        assert connection.execute("SELECT is_active_data FROM meeting").fetchone()[0] == 0
        assert connection.execute("SELECT ingestion_status FROM meeting").fetchone()[0] != "ready"


def test_missing_or_invalid_original_has_actionable_status_without_indexed_data(app, client):
    """Expose failures even when the source itself cannot be retrieved, without leaking bad line text."""
    session, meeting = upload(client)
    store = app.extensions["conversation_store"]
    with store._connection() as connection:
        key = connection.execute("SELECT source_key FROM meeting").fetchone()[0]
    source = store.artifacts.path(key)
    source.write_bytes(b"[00:01] Isha: Good.\nPRIVATE_INVALID_LINE")
    worker, milvus, _ = worker_for(app)
    assert worker.run(once=True)["status"] == "failed"
    error = status(client, session)["ingestionError"]
    assert "line 2" in error["message"] and "PRIVATE_INVALID_LINE" not in error["message"]
    assert not milvus.client.records
    source.unlink()
    assert status(client, session)["ingestionStatus"] == "failed"
    assert client.post(f"/api/conversations/{session}/files/{meeting}/retry").status_code == 409


def test_status_retry_tenant_session_scope_and_ready_retry_conflict(app, client):
    """Reject cross-scope access and explicit retry requests for jobs already queued or completed."""
    session, meeting = upload(client)
    assert client.post(f"/api/conversations/{session}/files/{meeting}/retry").status_code == 409
    other_session = client.post("/api/conversations", json={"title": "Other"}).json["id"]
    assert (
        client.post(f"/api/conversations/{other_session}/files/{meeting}/retry").status_code == 404
    )
    other = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": app.config["DATABASE_URL"],
            "WORKSPACE_TENANT_ID": str(uuid4()),
        }
    )
    try:
        assert (
            other.test_client().get(f"/api/conversations/{session}/files/status").status_code == 404
        )
        assert (
            other.test_client()
            .post(f"/api/conversations/{session}/files/{meeting}/retry")
            .status_code
            == 404
        )
    finally:
        other.extensions["conversation_store"].engine.dispose()
    worker, _, _ = worker_for(app)
    worker.run(once=True)
    assert client.post(f"/api/conversations/{session}/files/{meeting}/retry").status_code == 409


def test_unknown_job_errors_never_expose_raw_text_or_credentials(app, client):
    """Store a generic retryable error for exceptions that were not sanitized by an adapter."""
    session, _ = upload(client)
    worker, _, embedder = worker_for(app)
    embedder.embed = Mock(side_effect=ValueError("private-key private-transcript"))
    assert worker.run(once=True)["status"] == "failed"
    assert "private-" not in str(status(client, session))


def test_crash_after_partial_write_recovers_with_same_ids_after_restart(app, client):
    """Recover an indexing row left by abrupt termination and replay already committed chunk IDs."""
    session, _ = upload(client, count=5)
    worker, milvus, _ = worker_for(app)
    original_upsert = milvus.client.upsert

    def crash_after_write(**kwargs):
        """Simulate a process exit after Milvus committed a batch but before SQLite completion."""
        original_upsert(**kwargs)
        raise SystemExit("Synthetic process exit")

    milvus.client.upsert = crash_after_write
    with pytest.raises(SystemExit):
        worker.run(once=True)
    assert status(client, session)["ingestionStatus"] == "indexing"
    committed = set(milvus.client.records)
    assert committed
    milvus.client.upsert = original_upsert
    restarted, _, _ = worker_for(app)
    restarted.indexer.milvus = milvus
    restarted.indexer.store.connection = milvus
    assert restarted.run(once=True)["status"] == "ready"
    assert committed.issubset(milvus.client.records)
    assert len(milvus.client.records) == 5


def test_graph_state_contains_only_ids_counts_and_verified_flag(app, client):
    """Keep raw turns, protected chunks, vectors, clients and credentials out of graph state."""
    upload(client)
    worker, _, _ = worker_for(app)
    invoke = worker.graph.invoke
    states = []

    def capture_state(initial, **kwargs):
        """Inspect graph input/output while allowing real nodes and ephemeral runtime context."""
        assert set(initial) == {"tenantid", "sessionid", "meeting_id", "verified"}
        result = invoke(initial, **kwargs)
        states.append(result)
        return result

    worker.graph.invoke = capture_state
    assert worker.run(once=True)["status"] == "ready"
    assert set(states[0]) == {
        "tenantid",
        "sessionid",
        "meeting_id",
        "turn_count",
        "chunk_count",
        "verified",
    }


def test_worker_cli_processes_one_meeting_and_flask_never_autostarts_it(app, client, monkeypatch):
    """Exercise the explicit worker command with real SQLite/graph behavior and provider doubles."""
    session, _ = upload(client)
    worker, _, embedder = worker_for(app)
    factory = Mock(return_value=worker)
    monkeypatch.setattr("ai_services.ingestion.commands.IngestionWorker", factory)
    assert not embedder.calls
    assert status(client, session)["ingestionStatus"] == "pending"
    result = app.test_cli_runner().invoke(args=["ingestion-worker", "--once"])
    assert result.exit_code == 0, result.output
    assert '"status": "ready"' in result.output
    factory.assert_called_once()
    assert status(client, session)["ingestionStatus"] == "ready"


def test_worker_notifies_supervisor_through_ready_pipe(app, client, monkeypatch):
    """Send readiness only through the inherited descriptor after worker ownership and recovery."""
    import os
    import select

    session, _ = upload(client)
    worker, _, _ = worker_for(app)
    monkeypatch.setattr("ai_services.ingestion.commands.IngestionWorker", Mock(return_value=worker))
    read_fd, write_fd = os.pipe()
    monkeypatch.setenv("_MEETING_WORKER_READY_FD", str(write_fd))
    try:
        result = app.test_cli_runner().invoke(args=["ingestion-worker", "--once"])
        assert result.exit_code == 0, result.output
        assert select.select([read_fd], [], [], 0.5)[0]
        assert os.read(read_fd, 16) == b"READY\n"
        assert "_MEETING_WORKER_READY_FD" not in os.environ
        assert status(client, session)["ingestionStatus"] == "ready"
    finally:
        os.close(read_fd)
        try:
            os.close(write_fd)
        except OSError:
            pass  # The worker closes its inherited descriptor immediately after notifying.
