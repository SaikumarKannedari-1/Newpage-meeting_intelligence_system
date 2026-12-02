"""Create the Flask API with local SQLite persistence and no AI client initialization."""

import logging
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from flask import Flask, g, jsonify, request
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import HTTPException

from ai_services.api.routes import blueprint
from ai_services.observability.logging import configure_logging
from ai_services.storage.conversations import ConversationStore
from ai_services.storage.milvus import init_milvus, log_milvus_startup_status


def create_app(config: dict | None = None) -> Flask:
    """Configure an independent Flask application with optional test overrides."""
    backend_root = Path(__file__).resolve().parents[2]
    load_dotenv(backend_root / ".env")
    app = Flask(__name__, instance_path=str(backend_root / "instance"))
    app.config.from_mapping(
        DATABASE_URL=os.environ.get("DATABASE_URL")
        or (f"sqlite:///{Path(app.instance_path) / 'conversations.sqlite3'}"),
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        MAX_FORM_MEMORY_SIZE=256 * 1024,
        MAX_FORM_PARTS=32,
        LOG_LEVEL=os.environ.get("LOG_LEVEL") or "INFO",
        LOG_COLORS=os.environ.get("LOG_COLORS", "true").lower() in {"true", "1", "yes"},
        MILVUS_URI=os.environ.get("MILVUS_URI", ""),
        MILVUS_TOKEN=os.environ.get("MILVUS_TOKEN", ""),
        MILVUS_DB_NAME=os.environ.get("MILVUS_DB_NAME") or "default",
        MILVUS_COLLECTION_NAME=os.environ.get("MILVUS_COLLECTION_NAME")
        or "meeting_transcript_chunks",
        MILVUS_EMBEDDING_DIMENSION=os.environ.get("MILVUS_EMBEDDING_DIMENSION") or None,
        MILVUS_TIMEOUT=os.environ.get("MILVUS_TIMEOUT") or 10.0,
        MILVUS_CHECK_ON_STARTUP=os.environ.get("MILVUS_CHECK_ON_STARTUP", "true").lower()
        in {"true", "1", "yes"},
    )
    if config:
        app.config.update(config)
    configure_logging(app, colors=app.config["LOG_COLORS"])
    init_milvus(app)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    app.extensions["conversation_store"] = ConversationStore(app.config["DATABASE_URL"])
    app.register_blueprint(blueprint)

    @app.before_request
    def limit_json_body() -> None:
        """Start request timing and retain the JSON limit alongside multipart upload limits."""
        g.request_started_at = perf_counter()
        if request.is_json:
            request.max_content_length = 64 * 1024

    @app.after_request
    def log_request(response):
        """Log method, route template, status, and elapsed time without user-supplied content."""
        duration_ms = (perf_counter() - g.get("request_started_at", perf_counter())) * 1000
        level = (
            logging.ERROR
            if response.status_code >= 500
            else logging.WARNING
            if response.status_code >= 400
            else logging.INFO
        )
        app.logger.log(
            level,
            "%s %s status=%s duration_ms=%.2f",
            request.method,
            request.url_rule.rule if request.url_rule else "<unmatched>",
            response.status_code,
            duration_ms,
        )
        return response

    @app.errorhandler(HTTPException)
    def http_error(error: HTTPException):
        """Keep standard status codes and headers while rendering API errors as JSON."""
        response = error.get_response()
        response.data = app.json.dumps(
            {"error": {"code": error.name.lower().replace(" ", "_"), "message": error.description}}
        )
        response.content_type = "application/json"
        return response

    @app.errorhandler(SQLAlchemyError)
    def storage_error(error: SQLAlchemyError):
        """Return a recoverable storage failure without exposing database details."""
        app.logger.error("Conversation storage operation failed: %s", type(error).__name__)
        return jsonify(
            error={
                "code": "storage_unavailable",
                "message": "Conversation storage is unavailable. Try again.",
            }
        ), 503

    app.logger.info("Meeting Intelligence API initialized")
    # Tests stay offline; normal startup checks can be disabled for maintenance or CLI-only use.
    if not app.testing and app.config["MILVUS_CHECK_ON_STARTUP"]:
        log_milvus_startup_status(app)
    return app
