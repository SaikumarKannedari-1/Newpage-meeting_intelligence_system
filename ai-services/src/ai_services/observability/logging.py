"""Configure readable, colored service logs without logging meeting content."""

import logging
import sys

from flask import Flask
from flask.logging import default_handler
from rich.console import Console
from rich.logging import RichHandler

from ai_services.observability.context import RequestContextFilter


class ServiceFormatter(logging.Formatter):
    """Keep the useful event first and append request correlation only when a request is active."""

    def format(self, record: logging.LogRecord) -> str:
        """Avoid duplicate request fields and meaningless placeholders on startup or worker logs."""
        message = super().format(record)
        correlation = getattr(record, "request_id", "-")
        if correlation != "-" and "request_id=" not in record.getMessage():
            return f"{message} request_id={correlation}"
        return message


def configure_logging(app: Flask, *, colors: bool = True) -> None:
    """Install one service handler, retaining root propagation for hosting and test tools."""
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
