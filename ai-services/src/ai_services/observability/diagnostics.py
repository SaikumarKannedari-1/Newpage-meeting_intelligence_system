"""Explain storage/provider failures without exposing SQL parameters, transcript text or credentials."""

import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from traceback import extract_tb

from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from werkzeug.exceptions import HTTPException


@dataclass(frozen=True)
class Diagnostic:
    """Carry fixed safe causes and corrective actions with optional native SQLite error identity."""

    code: str
    reason: str
    action: str
    sqlite_code: int | None = None
    sqlite_name: str = "-"


def diagnose(error: BaseException) -> Diagnostic:
    """Unwrap DBAPI errors and classify trusted error codes; never echo arbitrary exception messages."""
    original = getattr(error, "orig", None)
    driver = original if isinstance(original, BaseException) else error
    code = getattr(driver, "sqlite_errorcode", None)
    code = code if type(code) is int else None
    base = code & 0xFF if code is not None else None
    name = getattr(driver, "sqlite_errorname", "-")
    name = name if isinstance(name, str) and re.fullmatch(r"SQLITE_[A-Z0-9_]+", name) else "-"
    text = str(driver).lower() if isinstance(driver, sqlite3.Error) else ""
    if (
        base in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
        or "database is locked" in text
        or "database table is locked" in text
    ):
        return Diagnostic(
            "sqlite_busy",
            "SQLite database is locked by another transaction",
            "Commit or roll back pending edits in DB Browser for SQLite or other writers, then retry. Keep write transactions short.",
            code,
            name,
        )
    if base == sqlite3.SQLITE_READONLY or "readonly database" in text:
        return Diagnostic(
            "sqlite_readonly",
            "SQLite database is read-only",
            "Check write permissions for the database file and its parent directory.",
            code,
            name,
        )
    if base == sqlite3.SQLITE_CANTOPEN or "unable to open database file" in text:
        return Diagnostic(
            "sqlite_cantopen",
            "SQLite database file could not be opened",
            "Check backend DATABASE_URL, parent directory existence and file/directory permissions.",
            code,
            name,
        )
    if "no such table" in text or "no such column" in text:
        return Diagnostic(
            "sqlite_schema_mismatch",
            "A required SQLite table or column is missing",
            "Confirm DATABASE_URL points to the intended database; run check-sqlite and review the canonical schema migration.",
            code,
            name,
        )
    if base == sqlite3.SQLITE_FULL:
        return Diagnostic(
            "sqlite_full",
            "SQLite filesystem has no remaining capacity",
            "Check free disk space and quota on the database filesystem.",
            code,
            name,
        )
    if base in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
        return Diagnostic(
            "sqlite_corrupt",
            "SQLite reported an invalid or corrupted database",
            "Stop writes and inspect database integrity and available backups.",
            code,
            name,
        )
    if base == sqlite3.SQLITE_CONSTRAINT:
        return Diagnostic(
            "sqlite_constraint",
            "A SQLite schema constraint rejected this write",
            "Check required fields, unique upload request IDs and the canonical table constraints.",
            code,
            name,
        )
    if base == sqlite3.SQLITE_IOERR:
        return Diagnostic(
            "sqlite_io",
            "SQLite encountered a filesystem I/O error",
            "Check the database filesystem, directory permissions and storage availability.",
            code,
            name,
        )
    if isinstance(error, PoolTimeoutError):
        return Diagnostic(
            "sqlite_pool_timeout",
            "The application connection pool timed out",
            "Check for long-held connections and concurrent database operations.",
        )
    if isinstance(driver, sqlite3.Error):
        return Diagnostic(
            "sqlite_error",
            "SQLite operation failed",
            "Check the operation, phase, native SQLite code and source location in this log.",
            code,
            name,
        )
    if isinstance(error, HTTPException):
        return Diagnostic(
            f"http_{error.code}",
            error.name,
            "Check the upload response for format, size or line-level validation details.",
        )
    # These adapters construct sanitized messages themselves; raw SDK exceptions are never allowlisted.
    safe_adapters = {
        "ai_services.ingestion.embeddings": {"EmbeddingError"},
        "ai_services.storage.transcript_chunks": {"ChunkStorageError"},
        "ai_services.storage.milvus": {"MilvusUnavailableError"},
        "ai_services.guardrails.privacy": {"PrivacyError"},
        "ai_services.ingestion.preflight": {"IngestionNotReady"},
    }
    if type(error).__name__ in safe_adapters.get(type(error).__module__, set()):
        return Diagnostic(
            "ingestion_dependency",
            str(error),
            "Check backend configuration, provider access and the scoped attachment status before retrying.",
        )
    return Diagnostic(
        "unexpected_error",
        "An operation failed; exception details were withheld to protect payload data",
        "Use error_type, operation/stage and source location to diagnose the failure.",
    )


def log_failure(logger, event: str, error: BaseException, **safe_context) -> Diagnostic:
    """Log actionable diagnostics and stack locations without traceback source lines or local variables."""
    detail = diagnose(error)
    frames = extract_tb(error.__traceback__) if error.__traceback__ else []
    locations = (
        " <- ".join(
            f"{Path(frame.filename).name}:{frame.name}:{frame.lineno}" for frame in frames[-4:]
        )
        or "-"
    )
    context = " ".join(f"{key}={value}" for key, value in safe_context.items())
    logger.error(
        "%s %s error_type=%s error_code=%s sqlite_code=%s sqlite_name=%s reason=%s action=%s location=%s",
        event,
        context,
        type(error).__name__,
        detail.code,
        detail.sqlite_code,
        detail.sqlite_name,
        detail.reason,
        detail.action,
        locations,
    )
    return detail


def rejected(logger, event: str, reason: str, error: Exception, **safe_context) -> Exception:
    """Log a stable reason code for a refused answer or evidence, tag the error, and return it.

    The ``reason`` attribute lets the final request-failure log name the cause without
    re-deriving it. Callers must pass only IDs, field names, types and counts in
    ``safe_context``; never transcript, question, quote or answer text.
    """
    error.reason = reason
    context = "".join(f" {key}={value}" for key, value in safe_context.items())
    logger.warning("%s reason=%s error_type=%s%s", event, reason, type(error).__name__, context)
    return error


def field_errors(error) -> str:
    """Summarize validation errors as ``location:type`` pairs without echoing any input values.

    Pydantic's ``input`` and ``msg`` can contain model output, and the location of an unexpected
    field is a model-chosen name, so that name is replaced and other locations are restricted to
    a safe character set and length.
    """
    items = set()
    for item in error.errors():
        location = tuple(item["loc"])
        if item["type"] == "extra_forbidden":
            location = (*location[:-1], "<unexpected-field>")
        items.add(
            re.sub(r"[^\w.:\-\[\]<>]", "?", f"{'.'.join(map(str, location))}:{item['type']}")[:80]
        )
    return ",".join(sorted(items)[:8]) or "-"


@contextmanager
def operation(logger, name: str, **safe_context):
    """Time a pipeline boundary while recording only explicitly supplied non-content metadata."""
    context = " ".join(f"{key}={value}" for key, value in safe_context.items())
    started = perf_counter()
    logger.info("%s phase=START %s", name, context)
    try:
        yield
    except BaseException as error:
        line = (
            re.search(r"\bline (\d+)\b", error.description)
            if isinstance(error, HTTPException)
            else None
        )
        log_failure(
            logger,
            name,
            error,
            phase="FAILED",
            duration_ms=f"{(perf_counter() - started) * 1000:.2f}",
            **safe_context,
            **({"source_line": line[1]} if line else {}),
        )
        raise
    logger.info(
        "%s phase=COMPLETE %s duration_ms=%.2f", name, context, (perf_counter() - started) * 1000
    )
