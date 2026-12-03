"""Create the Flask API with local SQLite persistence and no AI client initialization."""

import logging
import os
import sqlite3
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import click
from dotenv import load_dotenv
from flask import Flask, g, jsonify, request
from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import HTTPException

from ai_services.api.routes import blueprint
from ai_services.ingestion.commands import register_indexing_commands
from ai_services.ingestion.preflight import IngestionNotReady, build_ingestion_preflight
from ai_services.observability.context import request_id
from ai_services.observability.diagnostics import log_failure
from ai_services.observability.langfuse import init_langfuse
from ai_services.observability.logging import configure_logging
from ai_services.storage.meeting_records import LOCAL_TENANT_ID
from ai_services.storage.milvus import init_milvus, log_milvus_startup_status
from ai_services.storage.sqlite import init_sqlite
from ai_services.workflows.qa_service import QAService


def create_app(config: dict | None = None) -> Flask:
    """Configure an independent Flask application with optional test overrides."""
    backend_root = Path(__file__).resolve().parents[2]
    load_dotenv(backend_root / ".env")
    app = Flask(__name__, instance_path=str(backend_root / "instance"))
    app.config.from_mapping(
        DATABASE_URL=os.environ.get("DATABASE_URL")
        or (f"sqlite:///{Path(app.instance_path) / 'conversations.sqlite3'}"),
        SQLITE_TIMEOUT=os.environ.get("SQLITE_TIMEOUT") or 10.0,
        PII_POLICY=os.environ.get("PII_POLICY") or "mask",
        PRESIDIO_LANGUAGE_MODEL=os.environ.get("PRESIDIO_LANGUAGE_MODEL") or "en_core_web_sm",
        TOKENIZER_PATH=os.environ.get("TOKENIZER_PATH") or "",
        EMBEDDING_BATCH_SIZE=os.environ.get("EMBEDDING_BATCH_SIZE") or 32,
        OPENAI_EMBEDDING_TIMEOUT=os.environ.get("OPENAI_EMBEDDING_TIMEOUT") or 30,
        MILVUS_VERIFY_ATTEMPTS=os.environ.get("MILVUS_VERIFY_ATTEMPTS") or 5,
        MILVUS_VERIFY_INTERVAL=os.environ.get("MILVUS_VERIFY_INTERVAL") or 0.5,
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        MAX_FORM_MEMORY_SIZE=256 * 1024,
        MAX_FORM_PARTS=32,
        LOG_LEVEL=os.environ.get("LOG_LEVEL") or "INFO",
        LOG_COLORS=os.environ.get("LOG_COLORS", "true").lower() in {"true", "1", "yes"},
        LANGFUSE_ENABLED=os.environ.get("LANGFUSE_ENABLED", "false"),
        LANGFUSE_PUBLIC_KEY=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
        LANGFUSE_SECRET_KEY=os.environ.get("LANGFUSE_SECRET_KEY", ""),
        LANGFUSE_BASE_URL=os.environ.get("LANGFUSE_BASE_URL", ""),
        LANGFUSE_TRACING_ENVIRONMENT=os.environ.get("LANGFUSE_TRACING_ENVIRONMENT")
        or "development",
        LANGFUSE_TIMEOUT=os.environ.get("LANGFUSE_TIMEOUT") or 3,
        LANGFUSE_SHUTDOWN_TIMEOUT=os.environ.get("LANGFUSE_SHUTDOWN_TIMEOUT") or 2,
        MILVUS_URI=os.environ.get("MILVUS_URI", ""),
        MILVUS_TOKEN=os.environ.get("MILVUS_TOKEN", ""),
        MILVUS_DB_NAME=os.environ.get("MILVUS_DB_NAME") or "default",
        MILVUS_COLLECTION_NAME=os.environ.get("MILVUS_COLLECTION_NAME")
        or "meeting_transcript_chunks",
        MILVUS_EMBEDDING_DIMENSION=os.environ.get("MILVUS_EMBEDDING_DIMENSION") or None,
        MILVUS_TIMEOUT=os.environ.get("MILVUS_TIMEOUT") or 10.0,
        MILVUS_CHECK_ON_STARTUP=os.environ.get("MILVUS_CHECK_ON_STARTUP", "true").lower()
        in {"true", "1", "yes"},
        WORKSPACE_TENANT_ID=LOCAL_TENANT_ID,
        OPENAI_API_KEY=os.environ.get("OPENAI_API_KEY", ""),
        OPENAI_CHAT_MODEL=os.environ.get("OPENAI_CHAT_MODEL", ""),
        **{
            name: os.environ.get(name) or default
            for name, default in (
                ("OPENAI_CHAT_TIMEOUT", 30),
                ("QA_MAX_MODEL_CALLS", 6),
                ("QA_MAX_TOOL_CALLS", 6),
                ("QA_TIMEOUT_SECONDS", 120),
                ("QA_MAX_CONTEXT_TOKENS", 24000),
                ("QA_MAX_OUTPUT_TOKENS", 1500),
                ("QA_AUTO_RETRIES", 1),
                ("GUARDRAILS_MODE", "off"),
                ("GUARDRAILS_ON_ERROR", "open"),
                ("GUARDRAILS_TIMEOUT_SECONDS", 10),
                ("GUARDRAILS_CONFIG_PATH", "config/guardrails"),
                ("INGESTION_WORKER_EMBEDDED", "true"),
                ("BACKEND_SHUTDOWN_TIMEOUT", 60),
            )
        },
        OPENAI_EMBEDDING_MODEL=os.environ.get("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small",
    )
    if config:
        app.config.update(config)
    configure_logging(app, colors=app.config["LOG_COLORS"])
    init_milvus(app)
    app.extensions["ingestion_preflight"] = app.config.get(
        "INGESTION_PREFLIGHT"
    ) or build_ingestion_preflight(app.config, app.extensions["milvus"])
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    init_sqlite(app)
    init_langfuse(app)
    app.extensions["qa_service"] = QAService(
        app.extensions["conversation_store"],
        app.extensions["milvus"],
        app.config,
        telemetry=app.extensions["langfuse"],
    )
    register_indexing_commands(app)
    app.register_blueprint(blueprint)

    @app.errorhandler(IngestionNotReady)
    def ingestion_not_ready(error):
        """Return safe dependency diagnostics without accepting an unprocessable attachment."""
        app.logger.warning("Ingestion preflight: NOT READY. %s", error)
        return jsonify(
            error={"code": "ingestion_not_ready", "message": str(error), "issues": error.issues}
        ), 503

    @app.cli.command("check-ingestion")
    def check_ingestion():
        """Check configuration and existing Zilliz metadata without model calls or remote writes."""
        try:
            report = app.extensions["ingestion_preflight"].require_ready()
        except IngestionNotReady as error:
            raise click.ClickException(str(error)) from None
        finally:
            app.extensions["milvus"].close()
        click.echo(app.json.dumps(report))

    @app.before_request
    def limit_json_body() -> None:
        """Start timing and correlation while retaining separate JSON and multipart body limits."""
        g.request_started_at = perf_counter()
        g.request_id = str(uuid4())
        g.log_context_token = request_id.set(g.request_id)
        if request.is_json:
            request.max_content_length = 64 * 1024

    @app.after_request
    def log_request(response):
        """Log a correlated route/status summary and expose its ID without reflecting request content."""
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
            "%s %s status=%s duration_ms=%.2f request_id=%s",
            request.method,
            request.url_rule.rule if request.url_rule else "<unmatched>",
            response.status_code,
            duration_ms,
            g.get("request_id", "-"),
        )
        response.headers["X-Request-ID"] = g.get("request_id", "-")
        return response

    @app.teardown_request
    def clear_log_context(error) -> None:
        """Release request-local correlation so another request or worker cannot inherit it."""
        token = g.pop("log_context_token", None)
        if token is not None:
            request_id.reset(token)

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
    @app.errorhandler(sqlite3.Error)
    def storage_error(error: SQLAlchemyError | sqlite3.Error):
        """Explain native SQLite failures safely and return a supportable correlation ID."""
        detail = log_failure(
            app.logger,
            "storage.request_failed",
            error,
            request_id=g.get("request_id", "-"),
            sqlite_timeout_s=app.extensions["conversation_store"].timeout,
        )
        return jsonify(
            error={
                "code": "storage_unavailable",
                "message": "Storage is busy with another database transaction. Finish pending database edits and retry."
                if detail.code == "sqlite_busy"
                else "Conversation storage is unavailable. Try again.",
                "reason_code": detail.code,
                "request_id": g.get("request_id", "-"),
            }
        ), 503

    app.logger.info("Meeting Intelligence API initialized")
    # Tests stay offline; normal startup checks can be disabled for maintenance or CLI-only use.
    if not app.testing and app.config["MILVUS_CHECK_ON_STARTUP"]:
        log_milvus_startup_status(app)
        try:
            app.extensions["ingestion_preflight"].require_ready()
        except IngestionNotReady as error:
            app.logger.error("Ingestion preflight: NOT READY. API startup will continue. %s", error)
    return app
