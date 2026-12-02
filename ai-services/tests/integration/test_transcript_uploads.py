"""Verify bounded TXT extraction, persistence, isolation, and atomic upload failures offline."""

import io
import json
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ai_services.app import create_app
from ai_services.ingestion.transcripts import MAX_TOTAL_BYTES
from ai_services.storage.conversations import TranscriptFile

TEXT = b"[09:12] Priya: First turn.\n[09:12] Ravi: Different turn at the same time."


def upload(client, url, files=None, **fields):
    """Build fresh multipart streams for each request, including repeated file fields."""
    return client.post(
        url,
        data={
            "files": [
                (io.BytesIO(content), name) for name, content in (files or [("review.txt", TEXT)])
            ],
            **fields,
        },
        content_type="multipart/form-data",
    )


def conversation(client):
    """Create an empty API conversation for append-upload tests."""
    return client.post("/api/conversations", json={}).get_json()["id"]


def test_create_with_files_and_retrieve_extracted_turns(client, app):
    """Create a conversation with two real files and verify stable extraction after reopening storage."""
    response = upload(
        client,
        "/api/conversations",
        [
            ("first.txt", b"\xef\xbb\xbf" + TEXT),
            ("second.TXT", "14:09 Priya — I’ll send the plan.".encode()),
        ],
        title="Review",
        metadata=json.dumps(
            [
                {"title": "Planning", "date": "2026-02-23"},
                {"title": "Follow-up", "date": "2026-02-25"},
            ]
        ),
    )
    assert response.status_code == 201
    result = response.get_json()
    first, second = result["files"]
    assert result["messages"] == []
    assert first["text"] == TEXT.decode()
    assert first["title"] == "Planning"
    assert first["sizeBytes"] == len(TEXT) + 3
    assert first["turns"][0]["timestamp"] == first["turns"][1]["timestamp"]
    assert first["turns"][0]["id"] != first["turns"][1]["id"]
    assert first["revisionId"] == first["id"] + "-r1"
    assert second["turns"][0]["speaker"] == "Priya"
    url = f"/api/conversations/{result['id']}/files"
    listing = client.get(url).get_json()["files"]
    assert len(listing) == 2
    assert "text" not in listing[0] and "turns" not in listing[0]
    reopened = create_app({"TESTING": True, "DATABASE_URL": app.config["DATABASE_URL"]})
    try:
        saved = reopened.test_client().get(f"{url}/{first['id']}").get_json()
        assert saved == first
    finally:
        reopened.extensions["conversation_store"].engine.dispose()


def test_append_plain_text_isolation_and_cascade(client, app):
    """Keep HTML literal, scope files to their parent conversation, and cascade deletion."""
    first, second = conversation(client), conversation(client)
    url = f"/api/conversations/{first}/files"
    response = upload(
        client, url, [("../../notes.txt", b"[00:01] User: <script>alert('text')</script>")]
    )
    assert response.status_code == 201
    file = response.get_json()["files"][0]
    assert file["filename"] == "notes.txt"
    assert "<script>" in file["text"]
    assert client.get(f"/api/conversations/{second}/files/{file['id']}").status_code == 404
    assert client.get(f"/api/conversations/{second}/files").get_json()["files"] == []
    assert client.delete(f"/api/conversations/{first}").status_code == 204
    with Session(app.extensions["conversation_store"].engine) as session:
        assert session.scalar(select(func.count()).select_from(TranscriptFile)) == 0


@pytest.mark.parametrize(
    "name,content,error",
    [
        ("bad.pdf", TEXT, ".txt"),
        ("empty.txt", b"\n  ", "empty"),
        ("binary.txt", b"[00:01] User: \x00bad", "control"),
        ("encoding.txt", b"\xff\xfeinvalid", "UTF-8"),
        ("line.txt", b"[00:01] User: Valid\nMissing format", "line 2"),
        ("time.txt", b"[00:99] User: Invalid", "timestamp"),
    ],
)
def test_invalid_batch_never_saves_partial_files(client, name, content, error):
    """Reject the complete batch and include a useful filename or line-level error."""
    identifier = conversation(client)
    url = f"/api/conversations/{identifier}/files"
    response = upload(client, url, [("valid.txt", TEXT), (name, content)])
    assert response.status_code == 400
    assert error in response.get_json()["error"]["message"]
    assert client.get(url).get_json()["files"] == []


def test_failed_create_with_files_does_not_create_conversation(client):
    """Validate the batch before creating its parent resource."""
    response = upload(client, "/api/conversations", [("bad.txt", b"Invalid")])
    assert response.status_code == 400
    assert client.get("/api/conversations").get_json()["total"] == 0


def test_file_count_is_cumulative_and_batch_is_atomic(client):
    """Allow ten total files and reject batch or incremental overflow without partial inserts."""
    identifier = conversation(client)
    url = f"/api/conversations/{identifier}/files"
    assert (
        upload(client, url, [(f"file-{index}.txt", TEXT) for index in range(9)]).status_code == 201
    )
    assert upload(client, url, [("tenth.txt", TEXT), ("eleventh.txt", TEXT)]).status_code == 400
    assert len(client.get(url).get_json()["files"]) == 9
    assert upload(client, url).status_code == 201
    assert upload(client, url).status_code == 400
    assert len(client.get(url).get_json()["files"]) == 10


def test_concurrent_uploads_cannot_bypass_count_limit(client, app):
    """Serialize competing uploads so only one can consume the final available file slot."""
    identifier = conversation(client)
    url = f"/api/conversations/{identifier}/files"
    upload(client, url, [(f"file-{index}.txt", TEXT) for index in range(9)])

    def send_one(index):
        """Issue an independent upload request from a concurrent worker."""
        with app.test_client() as worker:
            return upload(worker, url, [(f"last-{index}.txt", TEXT)]).status_code

    with ThreadPoolExecutor(max_workers=2) as workers:
        statuses = list(workers.map(send_one, range(2)))
    assert sorted(statuses) == [201, 400]
    assert len(client.get(url).get_json()["files"]) == 10


def test_exact_byte_limit_and_incremental_overflow(client):
    """Accept exactly fifteen MiB, then reject any extra file and oversized individual files."""
    identifier = conversation(client)
    url = f"/api/conversations/{identifier}/files"
    prefix = b"[00:01] User: "
    content = prefix + b"x" * (MAX_TOTAL_BYTES - len(prefix))
    assert upload(client, url, [("limit.txt", content)]).status_code == 201
    assert upload(client, url).status_code == 413
    assert upload(client, url, [("over.txt", content + b"x")]).status_code == 413
    assert len(client.get(url).get_json()["files"]) == 1


@pytest.mark.parametrize(
    "metadata",
    [
        "invalid-json",
        "{}",
        "[]",
        '[{"unexpected":true}]',
        '[{"date":"not-a-date"}]',
        '[{"title":""}]',
    ],
)
def test_invalid_metadata_is_rejected(client, metadata):
    """Validate metadata structure, dates, and title limits independently of client previews."""
    url = f"/api/conversations/{conversation(client)}/files"
    assert upload(client, url, metadata=metadata).status_code == 400
    assert client.get(url).get_json()["files"] == []


def test_missing_files_bad_fields_missing_resources_and_transport_limit(client):
    """Provide JSON errors for malformed multipart requests, unknown resources, and oversized bodies."""
    url = f"/api/conversations/{conversation(client)}/files"
    assert client.post(url, json={}).status_code == 415
    assert client.post(url, data={}, content_type="multipart/form-data").status_code == 400
    assert upload(client, url, [(f"f-{index}.txt", TEXT) for index in range(11)]).status_code == 400
    assert client.post(url, data={"file": (io.BytesIO(TEXT), "a.txt")}).status_code == 400
    assert upload(client, f"/api/conversations/{uuid4()}/files").status_code == 404
    assert client.get(f"/api/conversations/{uuid4()}/files").status_code == 404
    assert upload(client, url, [("huge.txt", b"x" * (16 * 1024 * 1024))]).status_code == 413
