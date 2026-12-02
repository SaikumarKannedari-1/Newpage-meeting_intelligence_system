"""Verify original-file durability, scoped idempotency, immutable attachments, and retry limits."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from ai_services.app import create_app
from ai_services.ingestion.transcripts import MAX_TOTAL_BYTES

SOURCE = b"\xef\xbb\xbf[00:01] Alice: Keep the original bytes.\r\n[00:02] Bob: Agreed.\r\n"


def send(client, session_id, requests, *, append=False):
    """Send fresh multipart streams with explicit, repeatable per-file request IDs."""
    metadata = []
    files = []
    for request in requests:
        files.append(
            (io.BytesIO(request.get("content", SOURCE)), request.get("filename", "review.txt"))
        )
        metadata.append({"uploadRequestId": request["id"], **request.get("metadata", {})})
    fields = {"metadata": json.dumps(metadata), "files": files}
    path = f"/api/conversations/{session_id}/files" if append else "/api/conversations"
    if not append:
        fields["sessionid"] = session_id
    return client.post(path, data=fields, content_type="multipart/form-data")


def test_original_bytes_source_key_and_retry_survive_restart(app, client):
    """Persist exact BOM/CRLF source bytes before SQL and return the same meeting after reconnecting."""
    session_id, request_id = str(uuid4()), str(uuid4())
    first = send(client, session_id, [{"id": request_id}])
    assert first.status_code == 201
    assert first.json["id"] == session_id
    meeting = first.json["files"][0]
    assert meeting["uploadRequestId"] == request_id
    assert meeting["originalSourceAvailable"] is True
    assert meeting["date"] == ""
    store = app.extensions["conversation_store"]
    with store._connection() as connection:
        row = dict(connection.execute("SELECT * FROM meeting").fetchone())
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
    source = store.artifacts.path(row["source_key"])
    assert source.read_bytes() == SOURCE
    assert source.stat().st_mode & 0o777 == 0o600
    assert row["source_key"].startswith("sources/")
    assert "review.txt" not in row["source_key"]
    assert row["meeting_date_time"] is None
    reopened = create_app({"TESTING": True, "DATABASE_URL": app.config["DATABASE_URL"]})
    try:
        second = send(reopened.test_client(), session_id, [{"id": request_id}])
        assert second.status_code == 201
        assert second.json["files"][0] == meeting
        with store._connection() as connection:
            assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 1
        assert source.read_bytes() == SOURCE
        assert not list((store.artifacts.root / "staging").iterdir())
        assert len(list((store.artifacts.root / "sources").rglob("*.txt"))) == 1
    finally:
        reopened.extensions["conversation_store"].engine.dispose()


def test_existing_requests_do_not_consume_full_count_limit(client, app):
    """Return an existing attachment at ten files and charge only genuinely new batch members."""
    session_id = str(uuid4())
    requests = [{"id": str(uuid4()), "filename": f"meeting-{index}.txt"} for index in range(10)]
    first = send(client, session_id, requests)
    assert first.status_code == 201
    repeated = send(client, session_id, [requests[0]], append=True)
    assert repeated.status_code == 201
    assert repeated.json["files"][0]["id"] == first.json["files"][0]["id"]
    mixed = send(client, session_id, [requests[0], {"id": str(uuid4())}], append=True)
    assert mixed.status_code == 400
    store = app.extensions["conversation_store"]
    with store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 10
    assert len(list((store.artifacts.root / "sources").rglob("*.txt"))) == 10
    assert not list((store.artifacts.root / "staging").iterdir())


def test_duplicate_at_exact_byte_limit_is_not_charged_twice(client):
    """Accept a full-size upload replay without charging its bytes again."""
    session_id = str(uuid4())
    prefix = b"[00:01] Alice: "
    request = {"id": str(uuid4()), "content": prefix + b"x" * (MAX_TOTAL_BYTES - len(prefix))}
    first = send(client, session_id, [request])
    assert first.status_code == 201
    repeated = send(client, session_id, [request], append=True)
    assert repeated.status_code == 201
    assert repeated.json["files"][0]["id"] == first.json["files"][0]["id"]


def test_concurrent_first_uploads_return_one_meeting_and_session(client, app):
    """Serialize duplicate first uploads across independent application instances using the unique SQL key."""
    session_id = str(uuid4())
    request = {"id": str(uuid4())}
    other = create_app({"TESTING": True, "DATABASE_URL": app.config["DATABASE_URL"]})

    def submit(application):
        """Use an independent Flask request context for each competing upload."""
        response = send(application.test_client(), session_id, [request])
        return response.status_code, response.json

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(submit, [app, other]))
        assert [code for code, _ in results] == [201, 201]
        assert results[0][1]["files"][0]["id"] == results[1][1]["files"][0]["id"]
        assert client.get("/api/conversations").json["total"] == 1
        with app.extensions["conversation_store"]._connection() as connection:
            assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 1
            assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
    finally:
        other.extensions["conversation_store"].engine.dispose()


def test_duplicate_returns_current_status_without_requeuing(client, app):
    """Keep failed/indexing/ready state authoritative when the original upload HTTP request is replayed."""
    session_id = str(uuid4())
    request = {"id": str(uuid4())}
    meeting = send(client, session_id, [request]).json["files"][0]
    store = app.extensions["conversation_store"]
    with store._connection(write=True) as connection:
        connection.execute(
            "UPDATE meeting SET ingestion_status='failed' WHERE meeting_id=?", (meeting["id"],)
        )
    repeated = send(client, session_id, [request])
    assert repeated.json["files"][0]["ingestionStatus"] == "failed"


@pytest.mark.parametrize("change", ["content", "metadata", "filename"])
def test_accepted_upload_is_immutable(client, app, change):
    """Reject reuse of an accepted ID for changed bytes or metadata without modifying the stored source."""
    session_id = str(uuid4())
    request = {"id": str(uuid4())}
    original = send(client, session_id, [request]).json["files"][0]
    changed = {
        **request,
        change: {
            "content": b"[00:01] Alice: Different words.",
            "metadata": {"title": "Different title"},
            "filename": "changed.txt",
        }[change],
    }
    response = send(client, session_id, [changed])
    assert response.status_code == 409
    assert "different file content or metadata" in response.json["error"]["message"]
    with app.extensions["conversation_store"]._connection() as connection:
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 1
    assert client.get(f"/api/conversations/{session_id}/files/{original['id']}").json == original


def test_request_ids_are_scoped_and_deletion_is_not_undone(client, app):
    """Allow the same request ID in another session and prevent a deleted session from being recreated."""
    request = {"id": str(uuid4())}
    first, second = str(uuid4()), str(uuid4())
    a = send(client, first, [request]).json["files"][0]
    b = send(client, second, [request]).json["files"][0]
    assert a["id"] != b["id"]
    client.delete(f"/api/conversations/{first}")
    assert send(client, first, [request]).status_code == 410
    with app.extensions["conversation_store"]._connection() as connection:
        assert (
            connection.execute(
                "SELECT is_active_data FROM meeting WHERE meeting_id=?", (a["id"],)
            ).fetchone()[0]
            == 0
        )


def test_genuine_source_metadata_is_preserved(client, app):
    """Store supplied UTC time, duration, attendance, and transcription actors without guessing missing values."""
    response = send(
        client,
        str(uuid4()),
        [
            {
                "id": str(uuid4()),
                "metadata": {
                    "meetingDateTime": "2026-12-02T12:00:00+05:30",
                    "meetingDurationSeconds": 72,
                    "audience": ["Alice", "Bob"],
                    "startedBy": "Alice",
                    "stoppedBy": "Bob",
                },
            }
        ],
    )
    assert response.status_code == 201
    with app.extensions["conversation_store"]._connection() as connection:
        row = dict(connection.execute("SELECT * FROM meeting").fetchone())
    assert row["meeting_date_time"] == "2026-12-02T06:30:00Z"
    assert row["meeting_duration_seconds"] == 72
    assert json.loads(row["audience"]) == ["Alice", "Bob"]
    assert row["started_by"] == "Alice"
    assert row["stopped_by"] == "Bob"


@pytest.mark.parametrize(
    "metadata",
    [
        {"uploadRequestId": "not-a-uuid"},
        {"meetingDateTime": "2026-12-02T12:00:00"},
        {"meetingDurationSeconds": -1},
        {"audience": {}},
        {"startedBy": 123},
    ],
)
def test_invalid_identity_or_source_metadata_saves_no_files(client, app, metadata):
    """Validate identity and metadata before staging original bytes or inserting any rows."""
    response = send(client, str(uuid4()), [{"id": str(uuid4()), "metadata": metadata}])
    assert response.status_code == 400
    assert not list(app.extensions["conversation_store"].artifacts.root.rglob("*.*"))


def test_preview_never_saves_or_returns_original_byte_payload(client, app):
    """Keep the preview API non-persisting and omit the private sourceBytes object from JSON."""
    response = client.post(
        "/api/conversations/files/preview",
        data={"files": (io.BytesIO(SOURCE), "review.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert "sourceBytes" not in response.json["files"][0]
    assert not list(app.extensions["conversation_store"].artifacts.root.rglob("*.*"))
