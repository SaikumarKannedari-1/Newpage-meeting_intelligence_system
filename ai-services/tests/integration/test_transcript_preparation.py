"""Prepare original uploaded sources while keeping SQLite status and chat records untouched."""

import io
from uuid import uuid4

import pytest
from werkzeug.exceptions import NotFound

from ai_services.ingestion.preparation import prepare_meeting
from ai_services.storage.conversations import ConversationStore
from tests.integration.test_durable_uploads import send
from tests.integration.test_teams_uploads import word_document
from tests.unit.test_section_chunking import IdentityMasker


def test_upload_then_prepare_sections_keeps_pending_and_creates_no_conversation_rows(app, client):
    """Read the persisted immutable TXT and prepare versioned chunks without indexing or status writes."""
    session = str(uuid4())
    source = b"## Launch readiness\n[00:01] Alice: QA needs review.\n## Actions\n[00:02] Bob: Send the plan."
    response = send(client, session, [{"id": str(uuid4()), "content": source}])
    assert response.status_code == 201
    meeting = response.json["files"][0]
    store = app.extensions["conversation_store"]
    chunks = prepare_meeting(store, session, meeting["id"], {}, masker=IdentityMasker())
    replay = prepare_meeting(store, session, meeting["id"], {}, masker=IdentityMasker())
    assert chunks == replay
    assert [chunk.meta_data["section_title"] for chunk in chunks] == ["Launch readiness", "Actions"]
    assert chunks[0].meta_data["fragments"][0]["turn_id"] == meeting["turns"][0]["id"]
    with store._connection() as connection:
        row = connection.execute("SELECT * FROM meeting").fetchone()
        assert row["ingestion_status"] == "pending"
        assert row["created_date"] == row["updated_date"]
        assert store.artifacts.path(row["source_key"]).read_bytes() == source
        assert connection.execute("SELECT count(*) FROM conversation").fetchone()[0] == 0


def test_scoping_and_soft_deleted_meetings_cannot_be_prepared(app, client):
    """Reject another session, another tenant, and a soft-deleted meeting before reading source content."""
    session = str(uuid4())
    meeting = send(client, session, [{"id": str(uuid4())}]).json["files"][0]
    store = app.extensions["conversation_store"]
    with pytest.raises(NotFound):
        prepare_meeting(store, str(uuid4()), meeting["id"], {}, masker=IdentityMasker())
    other = ConversationStore(app.config["DATABASE_URL"], tenant_id=str(uuid4()))
    try:
        with pytest.raises(NotFound):
            prepare_meeting(other, session, meeting["id"], {}, masker=IdentityMasker())
    finally:
        other.engine.dispose()
    client.delete(f"/api/conversations/{session}")
    with pytest.raises(NotFound):
        prepare_meeting(store, session, meeting["id"], {}, masker=IdentityMasker())


@pytest.mark.parametrize("extension", ["docx", "vtt", "vdt"])
def test_teams_sources_preserve_coordinates_and_stable_turn_ids(app, client, extension):
    """Keep DOCX paragraph spans and VTT cue positions when reparsing stored originals."""
    if extension == "docx":
        source = word_document(
            ["## Planning", "Alice", "0:09", "We need QA.", "## Actions", "Bob 0:09", "Send notes."]
        )
    else:
        source = b"WEBVTT\n\n00:00:09.000 --> 00:00:10.000\n<v Alice>We need QA.</v>\n\n00:00:09.000 --> 00:00:11.000\n<v Bob>Next topic: Actions. Send notes.</v>"
    response = client.post(
        "/api/conversations", data={"files": (io.BytesIO(source), f"review.{extension}")}
    )
    assert response.status_code == 201
    meeting = response.json["files"][0]
    chunks = prepare_meeting(
        app.extensions["conversation_store"],
        response.json["id"],
        meeting["id"],
        {},
        masker=IdentityMasker(),
    )
    refs = [
        part for chunk in chunks for part in chunk.meta_data["fragments"] if not part["overlap"]
    ]
    assert [part["turn_id"] for part in refs] == [turn["id"] for turn in meeting["turns"]]
    assert len({part["turn_id"] for part in refs}) == 2
    assert [part["line_start"] for part in refs] == [
        turn["lineNumber"] for turn in meeting["turns"]
    ]
    assert all(part["line_end"] >= part["line_start"] for part in refs)
    assert refs[0]["original_timestamp"] == ("0:09" if extension == "docx" else "00:00:09.000")
