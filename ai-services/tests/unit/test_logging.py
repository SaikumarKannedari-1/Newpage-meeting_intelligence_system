"""Verify colored logs, request diagnostics, and exclusion of meeting content."""

import logging
from io import BytesIO

import pytest

from ai_services.observability.logging import configure_logging


@pytest.mark.parametrize("colors", [True, False])
def test_logging_colors_and_repeated_configuration(app, capsys, colors):
    """Honor the color flag without duplicating logs when the app is configured again."""
    configure_logging(app, colors=colors)
    configure_logging(app, colors=colors)
    app.logger.warning("Configuration verification")
    output = capsys.readouterr().err
    assert output.count("Configuration verification") == 1
    assert ("\x1b[" in output) is colors


def test_request_logs_use_route_templates_and_omit_content(client, caplog):
    """Report status and duration while keeping question text and query parameters private."""
    with caplog.at_level(logging.INFO, logger="ai_services"):
        created = client.post("/api/conversations", json={"title": "private meeting title"})
        conversation_id = created.json["id"]
        client.post(
            f"/api/conversations/{conversation_id}/messages?secret=private-query",
            json={"content": "private question content"},
        )
        client.get("/private-unmatched-path?secret=private-query")
    assert "POST /api/conversations/<uuid:conversation_id>/messages status=201" in caplog.text
    assert "duration_ms=" in caplog.text
    assert "GET <unmatched> status=404" in caplog.text
    for secret in (
        conversation_id,
        "private meeting title",
        "private question content",
        "private-query",
        "private-unmatched-path",
    ):
        assert secret not in caplog.text


def test_upload_logs_report_counts_without_transcript_text(client, caplog):
    """Describe successful extraction without including filenames or speaker content."""
    with caplog.at_level(logging.INFO, logger="ai_services"):
        response = client.post(
            "/api/conversations",
            data={"files": (BytesIO(b"[09:12] Priya: private transcript content"), "private.txt")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 201
    assert "Transcript upload extracted and saved files=1 bytes=" in caplog.text
    assert "private transcript content" not in caplog.text
    assert "private.txt" not in caplog.text


def test_provider_debug_payloads_are_suppressed_while_service_events_remain(app, caplog):
    """Override inherited SDK debug settings without hiding safe application-stage diagnostics."""
    providers = ("openai", "httpx", "httpcore", "langchain", "langchain_core", "langsmith")
    for name in providers:
        logging.getLogger(name).setLevel(logging.DEBUG)
    configure_logging(app, colors=False)
    with caplog.at_level(logging.DEBUG):
        for name in providers:
            logging.getLogger(name).debug("private-provider-payload")
        logging.getLogger("ai_services").info("qa.safe_stage_checked")
    assert "private-provider-payload" not in caplog.text
    assert "qa.safe_stage_checked" in caplog.text
