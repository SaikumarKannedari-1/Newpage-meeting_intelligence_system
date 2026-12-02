"""Verify bound log fields reach formatted output without duplication or cross-request leakage."""

import logging

import pytest

from ai_services.observability.context import RequestContextFilter, bound_log_fields, request_id
from ai_services.observability.logging import ServiceFormatter


def render(message: str) -> str:
    """Run one record through the real filter and formatter, exactly as the Rich handler does."""
    record = logging.LogRecord("ai_services.test", logging.INFO, __file__, 1, message, (), None)
    RequestContextFilter().filter(record)
    return ServiceFormatter("%(name)s | %(message)s").format(record)


def test_bound_fields_are_appended_to_every_line():
    """Attach session and exchange IDs without each call site repeating them."""
    with bound_log_fields(session_id="s-1", exchange_id="e-1"):
        line = render("qa.tool_complete tool=search_meetings")
    assert line.endswith("qa.tool_complete tool=search_meetings session_id=s-1 exchange_id=e-1")


def test_fields_already_written_in_the_message_are_not_duplicated():
    """Keep existing explicit fields as they are and append only the missing ones."""
    with bound_log_fields(session_id="s-1", exchange_id="e-1"):
        line = render("qa.request_started session_id=s-1 meetings=1")
    assert line.count("session_id=") == 1 and line.count("exchange_id=e-1") == 1


def test_fields_do_not_outlive_the_block_or_leak_after_an_error():
    """Reuse of a worker thread must never carry one question's identifiers into the next."""
    with bound_log_fields(exchange_id="e-1"):
        pass
    assert "exchange_id" not in render("next.event")
    with pytest.raises(RuntimeError), bound_log_fields(exchange_id="e-2"):
        raise RuntimeError("boom")
    assert "exchange_id" not in render("after.error")


def test_nested_bindings_merge_and_restore_the_outer_scope():
    """Let a stage add detail while the surrounding request identifiers stay in place."""
    with bound_log_fields(session_id="s-1"):
        with bound_log_fields(meeting_id="m-1"):
            inner = render("inner")
        outer = render("outer")
    assert "session_id=s-1" in inner and "meeting_id=m-1" in inner
    assert "session_id=s-1" in outer and "meeting_id" not in outer


def test_request_id_is_still_appended_after_bound_fields():
    """Preserve the existing request correlation behavior alongside the new fields."""
    token = request_id.set("req-9")
    try:
        with bound_log_fields(session_id="s-1"):
            line = render("event")
    finally:
        request_id.reset(token)
    assert line.endswith("session_id=s-1 request_id=req-9")
