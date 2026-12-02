"""Correlate service logs using server-generated IDs without accepting untrusted log labels."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

request_id = ContextVar("meeting_request_id", default="-")
log_fields: ContextVar[dict[str, str] | None] = ContextVar("meeting_log_fields", default=None)


@contextmanager
def bound_log_fields(**fields: object) -> Iterator[None]:
    """Attach non-content identifiers (for example session and exchange IDs) to every log line.

    Fields apply to all service logs emitted inside the block and are removed on exit, even on
    errors, so one request or job can never leak identifiers into the next one that reuses the
    thread. Callers must pass only IDs and counts, never transcript, question or answer text.
    """
    token = log_fields.set(
        {**(log_fields.get() or {}), **{key: str(value) for key, value in fields.items()}}
    )
    try:
        yield
    finally:
        log_fields.reset(token)


class RequestContextFilter(logging.Filter):
    """Attach the current request correlation ID and bound log fields to each service record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Enrich a record without changing its message, arguments or propagation behavior."""
        record.request_id = request_id.get()
        record.log_fields = log_fields.get() or {}
        return True
