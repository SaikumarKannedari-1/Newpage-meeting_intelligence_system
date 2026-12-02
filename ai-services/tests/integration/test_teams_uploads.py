"""Exercise real Teams document/caption extraction without indexing or LLM calls."""

from io import BytesIO
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import pytest


def word_document(paragraphs):
    """Build a small Word document from explicit transcript paragraph fixtures."""
    stream = BytesIO()
    body = "".join(f"<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>" for text in paragraphs)
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            + body
            + "</w:body></w:document>",
        )
    return stream.getvalue()


def upload(client, filename, content, path="/api/conversations"):
    """Submit one actual multipart file to create or preview an extraction."""
    return client.post(
        path, data={"files": (BytesIO(content), filename)}, content_type="multipart/form-data"
    )


@pytest.mark.parametrize("extension", ["vtt", "vdt", "VTT"])
def test_caption_upload_and_duplicate_timestamps(client, extension):
    """Persist WebVTT speakers, inline formatting, multiline text, and distinct source identities."""
    content = b"\xef\xbb\xbfWEBVTT\r\n\r\nNOTE ignored annotation\r\n\r\ncue-one\r\n00:00:09.120 --> 00:00:12.500 align:start\r\n<v Alice><b>Review</b> the &lt;plan&gt;.\r\nSecond line.</v>\r\n\r\n00:00:09.120 --> 00:00:13.000\r\n<v Bob>I will share notes.</v>\r\n"
    response = upload(client, f"teams.{extension}", content)
    assert response.status_code == 201
    file = response.json["files"][0]
    assert [turn["speaker"] for turn in file["turns"]] == ["Alice", "Bob"]
    assert [turn["timestamp"] for turn in file["turns"]] == ["00:09", "00:09"]
    assert file["turns"][0]["text"] == "Review the <plan>.\nSecond line."
    assert file["turns"][0]["id"] != file["turns"][1]["id"]
    assert client.get(f"/api/conversations/{response.json['id']}/files/{file['id']}").json == file


def test_docx_teams_headers_and_multiline_speech(client):
    """Ignore the export heading and group spoken paragraphs beneath Teams speaker/time labels."""
    response = upload(
        client,
        "teams.docx",
        word_document(
            [
                "Project review",
                "December 2, 2026",
                "Alice started transcription",
                "Alice 0:03",
                "Please review the layout.",
                "Keep the <notes> literal.",
                "Bob",
                "0:03",
                "I will send the notes.",
                "Alice stopped transcription",
            ]
        ),
    )
    assert response.status_code == 201
    file = response.json["files"][0]
    assert file["title"] == "teams"
    assert [(turn["timestamp"], turn["speaker"]) for turn in file["turns"]] == [
        ("00:03", "Alice"),
        ("00:03", "Bob"),
    ]
    assert file["turns"][0]["text"] == "Please review the layout.\nKeep the <notes> literal."
    assert file["turns"][1]["text"] == "I will send the notes."
    assert len({turn["id"] for turn in file["turns"]}) == 2


def test_preview_does_not_create_or_persist_any_conversation(client):
    """Extract documents for confirmation without changing server history."""
    before = client.get("/api/conversations").json["total"]
    response = upload(
        client,
        "review.docx",
        word_document(["[09:12] Alice: Review notes."]),
        "/api/conversations/files/preview",
    )
    assert response.status_code == 200
    assert response.json["files"][0]["turns"][0]["speaker"] == "Alice"
    assert client.get("/api/conversations").json["total"] == before


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("invalid.docx", b"Not a Word file", "not a readable DOCX"),
        (
            "empty.docx",
            word_document(["Just a document without speaker timing"]),
            "no timestamped speakers",
        ),
        ("empty-turn.docx", word_document(["Alice 0:03"]), "no spoken text"),
        ("bad-time.docx", word_document(["Alice 0:99", "Words"]), "invalid timestamp"),
        ("broken.vtt", b"WEBVTT\n\n00:00:01.000 --> broken\n<v Alice>Words</v>", "line 3"),
        ("bad-time.vtt", b"WEBVTT\n\n00:00:99.000 --> 00:01:00.000\nWords", "invalid timestamp"),
        ("reversed.vtt", b"WEBVTT\n\n00:00:02.000 --> 00:00:01.000\nWords", "end must be after"),
        ("empty.vtt", b"WEBVTT\n\n", "no caption cues"),
        ("not-webvtt.vdt", b"unrelated binary document", "WEBVTT header"),
    ],
)
def test_invalid_teams_files_are_actionable_and_not_saved(client, filename, content, message):
    """Reject malformed documents and captions with a useful error and no partial parent row."""
    before = client.get("/api/conversations").json["total"]
    response = upload(client, filename, content)
    assert response.status_code == 400
    assert message in response.json["error"]["message"]
    assert client.get("/api/conversations").json["total"] == before


def test_docx_entity_declarations_are_rejected(client):
    """Avoid expanding untrusted XML entities from uploaded Word documents."""
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        archive.writestr(
            "word/document.xml",
            '<!DOCTYPE document [<!ENTITY x "secret">]><document>&x;</document>',
        )
    response = upload(client, "unsafe.docx", stream.getvalue())
    assert response.status_code == 400
    assert "entity declarations" in response.json["error"]["message"]


def test_docx_expansion_limit(client):
    """Reject a highly compressed Word XML payload that exceeds the extraction budget."""
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"x" * (15 * 1024 * 1024 + 1))
    assert upload(client, "large.docx", stream.getvalue()).status_code == 413


def test_preview_requires_multipart(client):
    """Keep preview content types consistent with persisted file upload contracts."""
    assert client.post("/api/conversations/files/preview", json={}).status_code == 415
