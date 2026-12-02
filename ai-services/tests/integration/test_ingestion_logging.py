"""Verify actionable correlated ingestion diagnostics without logging private payloads or SQL values."""

import logging
import sqlite3
from uuid import UUID, uuid4

from ai_services.observability.context import request_id
from tests.integration.test_durable_uploads import send
from tests.integration.test_ingestion_worker import upload, worker_for


def test_real_write_lock_reports_sqlite_busy_and_retry_succeeds(app, client, caplog):
    """Reproduce a DB Browser-style open write transaction and expose its exact native cause safely."""
    store = app.extensions["conversation_store"]
    store.timeout = 0.03
    store.engine.dispose()
    session, upload_id = str(uuid4()), str(uuid4())
    request = {
        "id": upload_id,
        "filename": "private-filename.txt",
        "content": b"[00:01] Private speaker: private transcript content",
    }
    blocker = sqlite3.connect(store.engine.url.database)
    try:
        blocker.execute("BEGIN IMMEDIATE")
        with caplog.at_level(logging.INFO, logger="ai_services"):
            response = send(client, session, [request])
        assert response.status_code == 503
        assert response.json["error"]["reason_code"] == "sqlite_busy"
        correlation = response.headers["X-Request-ID"]
        assert str(UUID(correlation)) == correlation
        assert response.json["error"]["request_id"] == correlation
        assert "another database transaction" in response.json["error"]["message"]
        assert "operation=create_conversation" in caplog.text
        assert "phase=begin_immediate" in caplog.text
        assert "sqlite_name=SQLITE_BUSY" in caplog.text
        assert "error_code=sqlite_busy" in caplog.text
        assert "Commit or roll back pending edits in DB Browser" in caplog.text
        assert "location=" in caplog.text
        assert not list((store.artifacts.root / "sources").rglob("*.txt"))
        assert "private-filename" not in caplog.text
        assert "private transcript content" not in caplog.text
        assert "Private speaker" not in caplog.text
    finally:
        blocker.rollback()
        blocker.close()
    assert request_id.get() == "-"
    recovered = send(client, session, [request])
    assert recovered.status_code == 201
    assert recovered.headers["X-Request-ID"] != correlation
    assert recovered.json["files"][0]["uploadRequestId"] == upload_id


def test_upload_and_pipeline_logs_show_all_stages_without_source_text(app, client, caplog):
    """Trace committed receipt, parsing, chunking, embeddings, upsert and verification by meeting ID."""
    with caplog.at_level(logging.INFO, logger="ai_services"):
        session, meeting = upload(client)
        worker, _, _ = worker_for(app)
        assert worker.run(once=True)["status"] == "ready"
    for event in (
        "upload.batch_received",
        "transcript.file_received",
        "transcript.parse phase=START",
        "transcript.parsed",
        "upload.stage_source phase=COMPLETE",
        "upload.persist phase=COMPLETE",
        "upload.accepted",
        "ingestion.chunks_prepared",
        "ingestion.embed phase=COMPLETE",
        "ingestion.upsert phase=COMPLETE",
        "Ingestion job: READY",
    ):
        assert event in caplog.text
    for stage in ("load_and_parse", "prepare_chunks", "embed_and_upsert", "verify"):
        assert f"stage={stage}" in caplog.text
    assert f"meeting_id={meeting}" in caplog.text and f"session_id={session}" in caplog.text
    assert "duration_ms=" in caplog.text and "source_lines=" in caplog.text
    assert "Synthetic item" not in caplog.text
    assert "Isha" not in caplog.text
    assert "review.txt" not in caplog.text
    assert all(
        getattr(record, "request_id", "-") == "-"
        for record in caplog.records
        if "ingestion.stage" in record.getMessage()
    )


def test_worker_failure_identifies_stage_and_sanitized_reason(app, client, caplog):
    """Explain a failed embedding batch rather than reporting only its Python exception class."""
    _, meeting = upload(client)
    worker, _, embedder = worker_for(app)
    embedder.fail_on_call = 1
    with caplog.at_level(logging.INFO, logger="ai_services"):
        assert worker.run(once=True)["status"] == "failed"
    assert "ingestion.job_failed" in caplog.text
    assert "stage=embed_and_upsert" in caplog.text
    assert f"meeting_id={meeting}" in caplog.text
    assert "Synthetic embedding failure; retry this meeting" in caplog.text
    assert "public_error_code=embedding_failed" in caplog.text


def test_parse_error_log_reports_source_line_without_bad_content(client, caplog):
    """Locate rejected source input while withholding the actual malformed line and private filename."""
    with caplog.at_level(logging.INFO, logger="ai_services"):
        response = send(
            client,
            str(uuid4()),
            [
                {
                    "id": str(uuid4()),
                    "filename": "private.txt",
                    "content": b"[00:01] Isha: Good.\nPRIVATE_BAD_LINE",
                }
            ],
        )
    assert response.status_code == 400
    assert "source_line=2" in caplog.text
    assert "PRIVATE_BAD_LINE" not in caplog.text and "private.txt" not in caplog.text


def test_untrusted_request_id_is_replaced_and_context_is_cleared(client, caplog):
    """Keep attacker-supplied log labels out of logs and restore request context after completion."""
    with caplog.at_level(logging.INFO, logger="ai_services"):
        response = client.post(
            "/api/conversations",
            json={"title": "Private title"},
            headers={"X-Request-ID": "private-untrusted-label"},
        )
    assert response.status_code == 201
    assert str(UUID(response.headers["X-Request-ID"])) == response.headers["X-Request-ID"]
    assert "private-untrusted-label" not in caplog.text
    assert "Private title" not in caplog.text
    assert request_id.get() == "-"
