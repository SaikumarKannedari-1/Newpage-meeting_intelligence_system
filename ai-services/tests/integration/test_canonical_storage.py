"""Verify canonical table usage, metadata separation, tenant scope, and soft deletion through Flask."""

import io
import sqlite3
from uuid import uuid4

import pytest

from ai_services.app import create_app
from ai_services.storage.conversations import ConversationStore


def test_upload_before_first_message_has_no_placeholder_exchange(client, app):
    """Create one pending meeting, preserve supplied date in its preview, and leave exchanges empty."""
    response = client.post(
        "/api/conversations",
        data={
            "files": (io.BytesIO(b"[00:01] Alice: Review the release."), "release.txt"),
            "metadata": '[{"title":"Release review","date":"2026-12-02"}]',
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 201
    data = response.json
    file = data["files"][0]
    store = app.extensions["conversation_store"]
    with store._connection() as connection:
        assert [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ] == ["conversation", "meeting"]
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
        row = dict(connection.execute("SELECT * FROM meeting").fetchone())
    assert row["meeting_id"] == file["id"]
    assert row["sessionid"] == data["id"]
    assert row["tenantid"] == store.tenant_id
    assert row["ingestion_status"] == file["ingestionStatus"] == "pending"
    assert row["source_filename"] == "release.txt"
    assert file["date"] == "2026-12-02"
    assert all(
        row[column] is None
        for column in (
            "meeting_date_time",
            "meeting_duration_seconds",
            "audience",
            "started_by",
            "stopped_by",
        )
    )
    assert store.artifacts.path(row["source_key"]).is_file()
    assert row["created_by"] == row["updated_by"] == "local-user"
    assert data["messages"] == []
    client.post(f"/api/conversations/{data['id']}/messages", json={"content": "What was reviewed?"})
    with store._connection() as connection:
        exchange = dict(connection.execute("SELECT * FROM conversation").fetchone())
    assert exchange["sessionid"] == data["id"]
    assert exchange["input"] == "What was reviewed?"
    assert exchange["output"] is None


def test_empty_session_and_rename_never_create_exchanges(client, app):
    """Persist chat metadata independently of question/answer records."""
    chat = client.post("/api/conversations", json={"title": "Empty chat"}).json
    assert (
        client.patch(f"/api/conversations/{chat['id']}", json={"title": "Renamed chat"}).status_code
        == 200
    )
    with app.extensions["conversation_store"]._connection() as connection:
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 0


def test_backend_tenants_cannot_read_or_modify_another_session(app, client):
    """Scope records and sidecar manifests by backend workspace rather than client-controlled claims."""
    chat = client.post(
        "/api/conversations",
        data={"files": (io.BytesIO(b"[00:01] Alice: Private."), "review.txt")},
        content_type="multipart/form-data",
    ).json
    second = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": app.config["DATABASE_URL"],
            "WORKSPACE_TENANT_ID": str(uuid4()),
        }
    )
    try:
        other = second.test_client()
        path = f"/api/conversations/{chat['id']}"
        assert other.get("/api/conversations").json["total"] == 0
        assert other.get(path).status_code == 404
        assert other.get(f"{path}/files/{chat['files'][0]['id']}").status_code == 404
        assert other.patch(path, json={"title": "Wrong tenant"}).status_code == 404
        assert other.post(f"{path}/messages", json={"content": "Wrong tenant"}).status_code == 404
        assert other.delete(path).status_code == 404
        assert client.get(path).status_code == 200
    finally:
        second.extensions["conversation_store"].engine.dispose()


def test_soft_deleted_sessions_remain_unavailable_after_restart(client, app):
    """Retain audited rows and previews without allowing deletion to be undone by metadata fallback."""
    chat = client.post(
        "/api/conversations",
        data={"files": (io.BytesIO(b"[00:01] Alice: Review."), "review.txt")},
        content_type="multipart/form-data",
    ).json
    path = f"/api/conversations/{chat['id']}"
    client.post(f"{path}/messages", json={"content": "Question"})
    assert client.delete(path).status_code == 204
    store = app.extensions["conversation_store"]
    with store._connection() as connection:
        assert connection.execute("SELECT is_active_data FROM meeting").fetchone()[0] == 0
        assert connection.execute("SELECT is_active_data FROM conversation").fetchone()[0] == 0
    reopened = ConversationStore(app.config["DATABASE_URL"])
    try:
        assert reopened.get(chat["id"]) is None
        assert reopened.list(20, 0)["total"] == 0
        assert reopened.get_file(chat["id"], chat["files"][0]["id"]) is None
        assert reopened.add_message(chat["id"], "Do not restore") is None
    finally:
        reopened.engine.dispose()


def test_missing_preview_returns_safe_storage_failure(client, app):
    """Distinguish missing extraction storage from a nonexistent meeting without leaking paths."""
    chat = client.post(
        "/api/conversations",
        data={"files": (io.BytesIO(b"[00:01] Alice: Review."), "review.txt")},
        content_type="multipart/form-data",
    ).json
    store = app.extensions["conversation_store"]
    store.artifacts.remove(store.artifacts.meeting_key(chat["files"][0]["id"]))
    response = client.get(f"/api/conversations/{chat['id']}/files/{chat['files'][0]['id']}")
    assert response.status_code == 503
    assert response.json["error"]["code"] == "storage_unavailable"
    assert str(store.artifacts.root) not in response.text


def test_extraction_artifacts_are_cleaned_up_on_database_insert_failure(client, app, monkeypatch):
    """Leave neither a partial session nor orphan extraction files if SQL rejects an attachment."""
    from ai_services.storage import conversations

    def fail_insert(*args, **kwargs):
        """Simulate a failed meeting insert after its preview file has been staged."""
        raise sqlite3.IntegrityError("simulated failure")

    monkeypatch.setattr(conversations, "insert_meeting", fail_insert)
    response = client.post(
        "/api/conversations",
        data={"files": (io.BytesIO(b"[00:01] Alice: Review."), "review.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    store = app.extensions["conversation_store"]
    assert list(store.artifacts.root.rglob("*.json")) == []
    assert store.list(20, 0)["total"] == 0


def test_legacy_schema_is_rejected_with_precise_mismatch_and_no_mutation(tmp_path):
    """Report missing canonical tables and unexpected legacy objects without creating more tables."""
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE conversations(id TEXT)")
    with pytest.raises(RuntimeError) as result:
        ConversationStore(f"sqlite:///{path}")
    assert "missing table meeting" in str(result.value)
    assert "unexpected table conversations" in str(result.value)
    assert "migrate_sqlite_schema.py" in str(result.value)
    with sqlite3.connect(path) as connection:
        assert connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall() == [("conversations",)]
