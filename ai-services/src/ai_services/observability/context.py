"""Correlate API logs using server-generated request IDs without accepting untrusted log labels."""

import logging
from contextvars import ContextVar

request_id = ContextVar("meeting_request_id", default="-")


class RequestContextFilter(logging.Filter):
    """Attach the current request correlation ID to each service log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Enrich a record without changing its message, arguments or propagation behavior."""
        record.request_id = request_id.get()
        return True
