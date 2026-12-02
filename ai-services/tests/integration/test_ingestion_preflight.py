"""Verify dependency guards through normal upload and command-line entry points."""

import io
from unittest.mock import Mock
from uuid import uuid4

from ai_services.ingestion.preflight import IngestionNotReady, IngestionPreflight
from tests.integration.test_durable_uploads import send


def unavailable(app):
    """Install a failing dependency checker and return its call spy."""
    service = Mock()
    service.require_ready.side_effect = IngestionNotReady(
        ["dense_vector.dim: expected 1536, actual 3072"]
    )
    app.extensions["ingestion_preflight"] = service
    return service


def test_new_upload_fails_before_sql_or_source_persistence(app, client):
    """Return actionable 503 details without creating a meeting, exchange, or source file."""
    service = unavailable(app)
    response = send(client, str(uuid4()), [{"id": str(uuid4())}])
    assert response.status_code == 503
    assert response.json["error"]["code"] == "ingestion_not_ready"
    assert "actual 3072" in response.json["error"]["issues"][0]
    service.require_ready.assert_called_once()
    store = app.extensions["conversation_store"]
    with store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
    assert not list(store.artifacts.root.rglob("*.*"))
    assert client.get("/api/conversations").status_code == 200


def test_preview_invalid_input_and_empty_chat_do_not_require_providers(app, client):
    """Keep preview and empty-chat creation available and prioritize actionable parsing errors."""
    service = unavailable(app)
    assert client.post("/api/conversations", json={"title": "Review"}).status_code == 201
    response = client.post(
        "/api/conversations/files/preview",
        data={"files": (io.BytesIO(b"[00:01] Isha: Agreed."), "review.txt")},
    )
    assert response.status_code == 200
    bad = send(
        client, str(uuid4()), [{"id": str(uuid4()), "content": b"[00:01] Isha: Agreed.\nbad line"}]
    )
    assert bad.status_code == 400
    assert "line 2" in bad.json["error"]["message"].lower()
    service.require_ready.assert_not_called()


def test_accepted_replay_bypasses_dependency_failure_at_attachment_limit(app, client):
    """Allow existing accepted requests offline even at quota, while guarding new session uploads."""
    session_id = str(uuid4())
    requests = [{"id": str(uuid4()), "filename": f"review-{index}.txt"} for index in range(10)]
    original = send(client, session_id, requests)
    assert original.status_code == 201
    service = unavailable(app)
    replay = send(client, session_id, requests[:1], append=True)
    assert replay.status_code == 201
    assert replay.json["files"][0]["id"] == original.json["files"][0]["id"]
    service.require_ready.assert_not_called()
    assert send(client, str(uuid4()), requests[:1]).status_code == 503
    assert send(client, session_id, [{"id": str(uuid4())}], append=True).status_code == 503
    assert service.require_ready.call_count == 2


def test_each_new_upload_rechecks_and_cli_reports_failure(app, client):
    """Avoid stale success caching and expose diagnostics through the maintenance command."""
    milvus = Mock()
    milvus.validate_collection.return_value = {"readOnly": True}
    app.extensions["ingestion_preflight"] = IngestionPreflight(
        {"OPENAI_API_KEY": "test-only"}, milvus
    )
    session_id = str(uuid4())
    assert send(client, session_id, [{"id": str(uuid4())}]).status_code == 201
    assert send(client, session_id, [{"id": str(uuid4())}], append=True).status_code == 201
    assert milvus.validate_collection.call_count == 2
    assert app.test_cli_runner().invoke(args=["check-ingestion"]).exit_code == 0
    unavailable(app)
    result = app.test_cli_runner().invoke(args=["check-ingestion"])
    assert result.exit_code == 1
    assert "actual 3072" in result.output
