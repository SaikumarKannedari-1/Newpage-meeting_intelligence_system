"""Check the application's existing SQLite connection using read-only queries."""

import logging
import sqlite3

import click
from flask import Flask
from sqlalchemy.exc import SQLAlchemyError

from ai_services.config.sqlite import SQLiteSettings
from ai_services.storage.conversations import ConversationStore

logger = logging.getLogger(__name__)
TABLES = ("meeting", "conversation")


class SQLiteUnavailableError(RuntimeError):
    """Report failed SQLite access without exposing database URLs or stored content."""


def check_sqlite(store: ConversationStore) -> tuple[str, ...]:
    """Check connectivity and readable application tables without reading rows or writing data."""
    try:
        with store.engine.connect() as connection:
            if connection.exec_driver_sql("SELECT 1").scalar_one() != 1:
                raise SQLiteUnavailableError(
                    "SQLite connectivity probe returned an unexpected result."
                )
            for table in TABLES:
                # Fixed application identifiers only; LIMIT 0 never returns meeting/chat content.
                connection.exec_driver_sql(f"SELECT 1 FROM {table} LIMIT 0").close()
    except (SQLAlchemyError, sqlite3.Error) as error:
        logger.error("SQLite connection check failed error_type=%s", type(error).__name__)
        raise SQLiteUnavailableError(
            "SQLite connection check failed. Check DATABASE_URL, database file/directory permissions, "
            "and the meeting/conversation schema."
        ) from None
    return TABLES


def init_sqlite(app: Flask) -> None:
    """Initialize required storage, log its startup status, and register a read-only CLI check."""
    logger.info("SQLite startup check: CHECKING")
    store = None
    try:
        settings = SQLiteSettings.from_config(app.config)
        store = ConversationStore(
            app.config["DATABASE_URL"],
            tenant_id=app.config["WORKSPACE_TENANT_ID"],
            timeout=settings.timeout,
        )
        tables = check_sqlite(store)
    except (SQLAlchemyError, sqlite3.Error, OSError, ValueError, RuntimeError) as error:
        if store is not None:
            store.engine.dispose()
        logger.error(
            "SQLite startup check: UNAVAILABLE error_type=%s. Required storage could not be initialized; API startup stopped.",
            type(error).__name__,
        )
        # SQLite is required by every persistence route; retain precise schema diagnostics.
        raise
    app.extensions["conversation_store"] = store
    logger.info("SQLite startup check: CONNECTED tables=%s", ",".join(tables))

    @app.cli.command("check-sqlite")
    def check_sqlite_command() -> None:
        """Probe the same configured store and return a nonzero exit on database access failure."""
        try:
            tables = check_sqlite(store)
        except SQLiteUnavailableError as error:
            raise click.ClickException(str(error)) from None
        click.echo(f"SQLite connection OK: tables={','.join(tables)}. Read-only check passed.")
