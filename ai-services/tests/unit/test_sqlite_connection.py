"""Verify SQLite startup diagnostics and read-only connectivity checks without cloud access."""

import logging
from pathlib import Path
from unittest.mock import Mock

import pytest
from sqlalchemy import event
from sqlalchemy.exc import OperationalError

from ai_services.app import create_app
from ai_services.config.sqlite import SQLiteSettings
from ai_services.storage.sqlite import SQLiteUnavailableError, check_sqlite


@pytest.mark.parametrize("value", ["invalid-private-value", "nan", "inf", 0, -1, 61])
def test_invalid_sqlite_timeout_is_sanitized(value):
    """Reject invalid or unbounded waits without reflecting raw configuration values."""
    with pytest.raises(ValueError, match="SQLITE_TIMEOUT") as result:
        SQLiteSettings.from_config({"SQLITE_TIMEOUT": value})
    assert "invalid-private-value" not in str(result.value)


@pytest.mark.parametrize("value", [None, ""])
def test_blank_sqlite_timeout_preserves_default(value):
    """Retain the previous ten-second wait when no timeout is configured."""
    assert SQLiteSettings.from_config({"SQLITE_TIMEOUT": value}).timeout == 10


def test_environment_settings_reach_database_and_pooled_connections(tmp_path, monkeypatch):
    """Load the environment URL and apply its lock timeout to new connections in the same pool."""
    database = tmp_path / "environment.sqlite3"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database}")
    monkeypatch.setenv("SQLITE_TIMEOUT", "2.5")
    app = create_app({"TESTING": True})
    store = app.extensions["conversation_store"]
    try:
        assert Path(store.engine.url.database) == database
        assert store.timeout == 2.5
        for _ in range(2):
            with store.engine.connect() as connection:
                assert connection.exec_driver_sql("PRAGMA busy_timeout").scalar_one() == 2500
                assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            store.engine.dispose()
    finally:
        store.engine.dispose()


def test_sqlite_probe_is_read_only_and_releases_connection(app):
    """Use only SELECT statements and return the connection to the existing pool."""
    store = app.extensions["conversation_store"]
    statements = []

    def record_sql(connection, cursor, statement, parameters, context, many):
        """Capture SQL statements without reading any stored meeting or message content."""
        statements.append(statement)

    event.listen(store.engine, "before_cursor_execute", record_sql)
    try:
        assert check_sqlite(store) == ("meeting", "conversation")
    finally:
        event.remove(store.engine, "before_cursor_execute", record_sql)
    assert statements == [
        "SELECT 1",
        "SELECT 1 FROM meeting LIMIT 0",
        "SELECT 1 FROM conversation LIMIT 0",
    ]
    assert store.engine.pool.checkedout() == 0


def test_cli_checks_actual_store_and_sanitizes_failures(app, monkeypatch, caplog):
    """Report a working database and hide driver details if later connection attempts fail."""
    runner = app.test_cli_runner()
    result = runner.invoke(args=["check-sqlite"])
    assert result.exit_code == 0
    assert "SQLite connection OK: tables=meeting,conversation" in result.output
    store = app.extensions["conversation_store"]
    monkeypatch.setattr(
        store.engine,
        "connect",
        Mock(side_effect=OperationalError("private-database-path", {}, Exception("private-data"))),
    )
    result = runner.invoke(args=["check-sqlite"])
    assert result.exit_code == 1
    assert "Check DATABASE_URL" in result.output
    assert "private-data" not in result.output + caplog.text
    assert "private-database-path" not in result.output + caplog.text
    with pytest.raises(SQLiteUnavailableError):
        check_sqlite(store)


def test_missing_table_is_not_recreated_by_probe(app):
    """Detect inaccessible application tables without running any repair or schema creation."""
    store = app.extensions["conversation_store"]
    with store.engine.begin() as connection:
        connection.exec_driver_sql("DROP TABLE conversation")
    result = app.test_cli_runner().invoke(args=["check-sqlite"])
    assert result.exit_code == 1
    with store.engine.connect() as connection:
        assert (
            connection.exec_driver_sql(
                "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='conversation'"
            ).scalar_one()
            == 0
        )


def test_startup_logs_sqlite_connected_without_cloud_checks(tmp_path, caplog):
    """Log local database readiness independently of the optional Milvus startup flag."""
    with caplog.at_level(logging.INFO, logger="ai_services"):
        app = create_app(
            {
                "TESTING": True,
                "DATABASE_URL": f"sqlite:///{tmp_path / 'startup.sqlite3'}",
                "MILVUS_CHECK_ON_STARTUP": False,
            }
        )
    try:
        assert "SQLite startup check: CHECKING" in caplog.text
        assert "SQLite startup check: CONNECTED tables=meeting,conversation" in caplog.text
    finally:
        app.extensions["conversation_store"].engine.dispose()


def test_required_database_failure_stops_startup_with_status_log(tmp_path, monkeypatch, caplog):
    """Log unavailable status and preserve fail-fast startup when SQLite cannot be initialized."""
    monkeypatch.setattr(
        "ai_services.storage.sqlite.ConversationStore",
        Mock(side_effect=RuntimeError("SQLite schema mismatch")),
    )
    with pytest.raises(RuntimeError, match="SQLite schema mismatch"):
        create_app({"TESTING": True, "DATABASE_URL": f"sqlite:///{tmp_path / 'failure.sqlite3'}"})
    assert "SQLite startup check: UNAVAILABLE" in caplog.text
    assert "API startup stopped" in caplog.text
