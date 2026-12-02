"""Configure readable, colored service logs without logging meeting content."""

import logging
import sys

from flask import Flask
from flask.logging import default_handler
from rich.console import Console
from rich.logging import RichHandler

from ai_services.observability.context import RequestContextFilter


class ServiceFormatter(logging.Formatter):
    """Keep the useful event first and append bound IDs and request correlation when present."""

    def format(self, record: logging.LogRecord) -> str:
        """Append bound fields and the request ID, skipping any already written in the message."""
        message = super().format(record)
        text = record.getMessage()
        extras = [
            f"{key}={value}"
            for key, value in getattr(record, "log_fields", {}).items()
            if f"{key}=" not in text
        ]
        correlation = getattr(record, "request_id", "-")
        if correlation != "-" and "request_id=" not in text:
            extras.append(f"request_id={correlation}")
        return f"{message} {' '.join(extras)}" if extras else message


def configure_logging(app: Flask, *, colors: bool = True) -> None:
    """Install colored service events and suppress SDK debug output that could contain model payloads."""
    for name in ("openai", "httpx", "httpcore", "langchain", "langchain_core", "langsmith"):
        logging.getLogger(name).setLevel(logging.WARNING)
    service_logger = logging.getLogger("ai_services")
    for handler in service_logger.handlers[:]:
        if getattr(handler, "_meeting_intelligence_handler", False):
            service_logger.removeHandler(handler)
            handler.close()
    handler = RichHandler(
        console=Console(
            file=sys.stderr, force_terminal=colors, color_system="standard" if colors else None
        ),
        show_path=False,
        markup=False,
        rich_tracebacks=False,
        log_time_format="%Y-%m-%d %H:%M:%S",
    )
    handler._meeting_intelligence_handler = True
    handler.addFilter(RequestContextFilter())
    handler.setFormatter(ServiceFormatter("%(name)s | %(message)s"))
    service_logger.addHandler(handler)
    service_logger.setLevel(app.config["LOG_LEVEL"])
    app.logger.removeHandler(default_handler)
    app.logger.setLevel(app.config["LOG_LEVEL"])
