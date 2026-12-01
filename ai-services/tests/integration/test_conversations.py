"""Exercise the conversation lifecycle through the public JSON API."""

from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from ai_services.app import create_app
from ai_services.storage.conversations import Message


def test_conversation_lifecycle(client, app):
    """Create, append, retrieve, rename, list, and delete a persistent conversation."""
    assert client.get("/api/conversations").get_json() == {
        "conversations": [],
        "total": 0,
        "limit": 20,
        "offset": 0,
    }
    created = client.post("/api/conversations", json={"title": "  Pilot review  "})
    assert created.status_code == 201
    conversation = created.get_json()
    conversation_id = conversation["id"]
    url = f"/api/conversations/{conversation_id}"
    assert created.headers["Location"] == url
    assert conversation["title"] == "Pilot review"
    assert conversation["messages"] == []
    assert conversation["createdAt"].endswith("Z")

    first = client.post(f"{url}/messages", json={"content": "What changed about the launch?"})
    assert first.status_code == 201
    message = first.get_json()
    assert message["role"] == "user"
    assert message["conversationId"] == conversation_id
    assert message["content"] == "What changed about the launch?"
    second = client.post(
        f"{url}/messages", json={"content": "<script>literal text</script>\nFollow-up"}
    )
    assert second.status_code == 201
    saved = client.get(url).get_json()
    assert [item["id"] for item in saved["messages"]] == [message["id"], second.get_json()["id"]]
    assert saved["messages"][1]["content"] == "<script>literal text</script>\nFollow-up"
    assert all(item["role"] == "user" for item in saved["messages"])
    assert saved["updatedAt"] >= saved["createdAt"]

    renamed = client.patch(url, json={"title": "Decisions"})
    assert renamed.status_code == 200
    assert renamed.get_json()["title"] == "Decisions"
    assert len(client.get(url).get_json()["messages"]) == 2
    listed = client.get("/api/conversations?limit=1&offset=0").get_json()
    assert listed["total"] == 1
    assert listed["conversations"][0]["id"] == conversation_id
    assert "messages" not in listed["conversations"][0]

    deleted = client.delete(url)
    assert deleted.status_code == 204
    assert deleted.data == b""
    assert client.get(url).status_code == 404
    assert client.get("/api/conversations").get_json()["total"] == 0
    with Session(app.extensions["conversation_store"].engine) as session:
        assert session.scalar(select(func.count()).select_from(Message)) == 0


def test_saved_data_survives_another_app_instance(app, client):
    """Reopen the same SQLite file to verify storage outlives an app instance."""
    conversation = client.post("/api/conversations", json={}).get_json()
    url = f"/api/conversations/{conversation['id']}"
    client.post(f"{url}/messages", json={"content": "Keep this message"})
    reopened = create_app({"TESTING": True, "DATABASE_URL": app.config["DATABASE_URL"]})
    try:
        response = reopened.test_client().get(url)
        assert response.status_code == 200
        assert response.get_json()["messages"][0]["content"] == "Keep this message"
    finally:
        reopened.extensions["conversation_store"].engine.dispose()


def test_messages_are_scoped_to_their_conversation(client):
    """Ensure a different conversation cannot acquire or expose another history."""
    first = client.post("/api/conversations", json={}).get_json()["id"]
    second = client.post("/api/conversations", json={}).get_json()["id"]
    client.post(f"/api/conversations/{first}/messages", json={"content": "First only"})
    assert client.get(f"/api/conversations/{second}").get_json()["messages"] == []
    client.delete(f"/api/conversations/{second}")
    assert len(client.get(f"/api/conversations/{first}").get_json()["messages"]) == 1


@pytest.mark.parametrize(
    "body",
    [
        {"title": " "},
        {"title": "x" * 161},
        {"title": None},
        {"title": 42},
        {"unknown": True},
        [],
        None,
    ],
)
def test_invalid_conversation_body_is_rejected(client, body):
    """Reject malformed titles and body shapes without creating partial records."""
    response = client.post("/api/conversations", json=body, content_type="application/json")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "bad_request"
    assert client.get("/api/conversations").get_json()["total"] == 0


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"content": " "},
        {"content": "x" * 10_001},
        {"content": 10},
        {"content": "hello", "role": "assistant"},
        {"content": None},
    ],
)
def test_invalid_messages_do_not_mutate_history(client, body):
    """Reject invalid text and client-supplied assistant roles."""
    conversation = client.post("/api/conversations", json={}).get_json()
    url = f"/api/conversations/{conversation['id']}"
    response = client.post(f"{url}/messages", json=body)
    assert response.status_code == 400
    assert client.get(url).get_json()["messages"] == []


@pytest.mark.parametrize(
    "query",
    [
        "limit=0",
        "limit=101",
        "limit=1.5",
        "limit=no",
        "offset=-1",
        "offset=no",
        "limit=1&limit=2",
        "offset=2147483648",
    ],
)
def test_invalid_pagination_is_rejected(client, query):
    """Return an actionable JSON error for invalid page parameters."""
    response = client.get(f"/api/conversations?{query}")
    assert response.status_code == 400
    assert response.get_json()["error"]["message"]


def test_pagination_has_stable_order_and_counts(client):
    """Paginate newest-first metadata and distinguish an empty page from an empty store."""
    ids = [
        client.post("/api/conversations", json={"title": str(index)}).get_json()["id"]
        for index in range(3)
    ]
    page = client.get("/api/conversations?limit=1&offset=1").get_json()
    assert page["total"] == 3
    assert page["conversations"][0]["id"] == ids[1]
    assert client.get("/api/conversations?offset=3").get_json()["conversations"] == []


def test_missing_resources_return_json_404(client):
    """Return consistent not-found errors for all operations on an absent ID."""
    url = f"/api/conversations/{uuid4()}"
    responses = [
        client.get(url),
        client.patch(url, json={"title": "Missing"}),
        client.delete(url),
        client.post(f"{url}/messages", json={"content": "Missing"}),
        client.get("/api/conversations/not-a-uuid"),
    ]
    for response in responses:
        assert response.status_code == 404
        assert response.get_json()["error"]["code"] == "not_found"


def test_json_content_type_malformed_body_and_size_limit(client):
    """Handle transport-level request errors with JSON and no partial writes."""
    assert client.post("/api/conversations", data="title=hello").status_code == 415
    malformed = client.post("/api/conversations", data="{oops", content_type="application/json")
    assert malformed.status_code == 400
    assert malformed.is_json
    oversized = client.post("/api/conversations", json={"title": "x" * 70_000})
    assert oversized.status_code == 413
    assert oversized.is_json
    method = client.put("/api/conversations", json={})
    assert method.status_code == 405
    assert "GET" in method.headers["Allow"]


def test_storage_failure_is_safe_and_recoverable(client, app, monkeypatch):
    """Expose a retryable storage error without leaking database or request details."""

    def fail_list(*args, **kwargs):
        """Simulate an unavailable database connection."""
        raise OperationalError("SECRET DATABASE DETAILS", {}, Exception("failure"))

    monkeypatch.setattr(app.extensions["conversation_store"], "list", fail_list)
    response = client.get("/api/conversations")
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "storage_unavailable"
    assert "SECRET" not in response.get_data(as_text=True)
