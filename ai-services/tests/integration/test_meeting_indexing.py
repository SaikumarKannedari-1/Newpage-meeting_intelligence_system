"""Index normally uploaded sources with provider doubles and verify scoped deletion and CLI behavior."""

from unittest.mock import Mock
from uuid import uuid4

import pytest

from ai_services.ingestion.embeddings import EmbeddingError
from ai_services.ingestion.indexing import MeetingUnavailableError, TranscriptIndexer, index_meeting
from ai_services.storage.conversations import ConversationStore
from tests.fakes_indexing import FakeEmbedder, FakeMilvus
from tests.integration.test_durable_uploads import send
from tests.unit.test_section_chunking import IdentityMasker


def uploaded(client):
    """Upload one short synthetic original through the existing multipart route before any message."""
    session_id = str(uuid4())
    response = send(
        client,
        session_id,
        [
            {
                "id": str(uuid4()),
                "content": b"## Actions\n[14:09] Isha: Send the synthetic revised plan.",
            }
        ],
    )
    assert response.status_code == 201
    return session_id, response.json["files"][0]["id"]


def indexer_for(app):
    """Build the real indexing coordinator with isolated provider adapters and test-only credentials."""
    config = {**app.config, "OPENAI_API_KEY": "test-only-key", "MILVUS_VERIFY_INTERVAL": 0}
    milvus, embedder = FakeMilvus(), FakeEmbedder()
    return TranscriptIndexer(config, milvus, embedder=embedder), milvus, embedder


def test_normal_upload_to_verified_chunks_without_chat_or_status_writes(app, client):
    """Prepare an uploaded original and confirm exact scoped vector records with no placeholder exchange."""
    session, meeting = uploaded(client)
    indexer, milvus, embedder = indexer_for(app)
    store = app.extensions["conversation_store"]
    result = index_meeting(store, session, meeting, app.config, indexer, masker=IdentityMasker())
    assert result.verified and len(result.chunk_ids) == 1
    record = milvus.client.records[result.chunk_ids[0]]
    assert record["tenantid"] == store.tenant_id
    assert record["sessionid"] == session
    assert record["meeting_id"] == meeting
    assert record["chunk_text"] == embedder.calls[0][0]
    assert record["meta_data"]["line_start"] == 2
    assert record["meta_data"]["fragments"][0]["turn_id"] == f"{meeting}-r1-line-2"
    with store._connection() as connection:
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0
        assert connection.execute("SELECT ingestion_status FROM meeting").fetchone()[0] == "pending"
    assert (
        client.get(f"/api/conversations/{session}/files/{meeting}").json["ingestionStatus"]
        == "pending"
    )


@pytest.mark.parametrize("moment", ["embedding", "write", "verification"])
def test_soft_delete_during_network_work_never_returns_success(app, client, monkeypatch, moment):
    """Reject late completion without reviving a deleted meeting or holding SQLite over network calls."""
    session, meeting = uploaded(client)
    indexer, milvus, embedder = indexer_for(app)
    store = app.extensions["conversation_store"]
    original_embed = embedder.embed
    original_query = milvus.client.query

    def delete_meeting():
        """Commit a separate SQLite write while indexing is between external operations."""
        assert store.delete(session)

    def embed_and_delete(texts):
        """Simulate deletion while the embedding request is in flight."""
        vectors = original_embed(texts)
        delete_meeting()
        return vectors

    def query_and_delete(**kwargs):
        """Simulate deletion while the final visibility read is in flight."""
        rows = original_query(**kwargs)
        delete_meeting()
        return rows

    if moment == "embedding":
        monkeypatch.setattr(embedder, "embed", embed_and_delete)
    elif moment == "write":
        milvus.client.after_write = delete_meeting
    else:
        monkeypatch.setattr(milvus.client, "query", query_and_delete)
    with pytest.raises(MeetingUnavailableError):
        index_meeting(store, session, meeting, app.config, indexer, masker=IdentityMasker())
    if moment == "embedding":
        assert not milvus.client.writes
    with store._connection() as connection:
        row = connection.execute("SELECT is_active_data,ingestion_status FROM meeting").fetchone()
        assert tuple(row) == (0, "pending")
    assert client.get(f"/api/conversations/{session}/files/{meeting}").status_code == 404


def test_wrong_tenant_or_session_cannot_embed_another_meeting(app, client):
    """Scope the source read and all activity checks before accessing either external provider."""
    session, meeting = uploaded(client)
    indexer, milvus, embedder = indexer_for(app)
    store = app.extensions["conversation_store"]
    with pytest.raises(MeetingUnavailableError):
        index_meeting(store, str(uuid4()), meeting, app.config, indexer, masker=IdentityMasker())
    other = ConversationStore(app.config["DATABASE_URL"], tenant_id=str(uuid4()))
    try:
        with pytest.raises(MeetingUnavailableError):
            index_meeting(other, session, meeting, app.config, indexer, masker=IdentityMasker())
    finally:
        other.engine.dispose()
    assert not embedder.calls and not milvus.client.writes


def test_explicit_cli_indexes_and_reports_failures_with_no_background_worker(
    app, client, monkeypatch
):
    """Exercise the normal CLI with real preparation/indexing and only provider operations doubled."""
    session, meeting = uploaded(client)
    indexer, milvus, embedder = indexer_for(app)
    monkeypatch.setattr(
        "ai_services.ingestion.commands.TranscriptIndexer", Mock(return_value=indexer)
    )
    assert not embedder.calls
    result = app.test_cli_runner().invoke(
        args=["index-transcript", "--session-id", session, "--meeting-id", meeting]
    )
    assert result.exit_code == 0, result.output
    assert '"verified": true' in result.output
    assert '"sqlite_status_changed": false' in result.output
    assert len(milvus.client.records) == 1
    embedder.embed = Mock(side_effect=EmbeddingError("Synthetic provider failure"))
    result = app.test_cli_runner().invoke(
        args=["index-transcript", "--session-id", session, "--meeting-id", meeting]
    )
    assert result.exit_code == 1
    assert "Synthetic provider failure" in result.output
