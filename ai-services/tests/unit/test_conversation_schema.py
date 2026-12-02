"""Verify the standalone conversation DDL without importing or connecting API routes."""

import re
import sqlite3
from pathlib import Path

import pytest

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "001_create_conversation.sql"
REQUIRED_VALUES = ("row-1", "session-1", "tenant-1", "entity-1", "user-1", "user-1")
INSERT_REQUIRED = (
    "INSERT INTO conversation (id, sessionid, tenantid, entityid, created_by, updated_by) "
    "VALUES (?, ?, ?, ?, ?, ?)"
)


@pytest.fixture
def database():
    """Apply the requested SQL to an isolated in-memory SQLite database."""
    connection = sqlite3.connect(":memory:")
    connection.executescript(SCHEMA_PATH.read_text())
    yield connection
    connection.close()


def test_defaults_and_optional_fields(database):
    """Verify optional values stay null and insert defaults use active data and UTC time."""
    database.execute(INSERT_REQUIRED, REQUIRED_VALUES)
    row = database.execute(
        "SELECT metadata, output, created_date, updated_date, is_active_data FROM conversation"
    ).fetchone()
    assert row[:2] == (None, None)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", row[2])
    assert row[2] == row[3]
    assert row[4] == 1


@pytest.mark.parametrize("metadata", [None, "{}", "[]", '"hello"', "123"])
def test_valid_json_metadata(database, metadata):
    """Accept null and any valid JSON value without narrowing the supplied CHECK constraint."""
    database.execute(INSERT_REQUIRED, REQUIRED_VALUES)
    database.execute("UPDATE conversation SET metadata = ?", (metadata,))
    assert database.execute("SELECT metadata FROM conversation").fetchone()[0] == metadata


def test_invalid_json_is_rejected(database):
    """Reject malformed JSON metadata at the database boundary."""
    database.execute(INSERT_REQUIRED, REQUIRED_VALUES)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
        database.execute("UPDATE conversation SET metadata = ?", ("{broken",))


@pytest.mark.parametrize("value", [0, 1])
def test_valid_active_flags(database, value):
    """Allow both active and inactive conversation rows."""
    database.execute(INSERT_REQUIRED, REQUIRED_VALUES)
    database.execute("UPDATE conversation SET is_active_data = ?", (value,))
    assert database.execute("SELECT is_active_data FROM conversation").fetchone()[0] == value


@pytest.mark.parametrize("value", [-1, 2, None])
def test_invalid_active_flags_are_rejected(database, value):
    """Reject out-of-range and null active flags according to the requested constraints."""
    database.execute(INSERT_REQUIRED, REQUIRED_VALUES)
    with pytest.raises(sqlite3.IntegrityError):
        database.execute("UPDATE conversation SET is_active_data = ?", (value,))


@pytest.mark.parametrize("position", range(6))
def test_required_columns_reject_null(database, position):
    """Require IDs and audit users on every conversation row."""
    values = list(REQUIRED_VALUES)
    values[position] = None
    with pytest.raises(sqlite3.IntegrityError, match="NOT NULL constraint failed"):
        database.execute(INSERT_REQUIRED, values)


def test_primary_key_is_unique(database):
    """Prevent duplicate conversation IDs without adding any extra identity constraints."""
    database.execute(INSERT_REQUIRED, REQUIRED_VALUES)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"):
        database.execute(INSERT_REQUIRED, REQUIRED_VALUES)


def test_history_index_columns_and_active_predicate(database):
    """Verify the tenant/session/time history index includes only active rows."""
    indexes = database.execute("PRAGMA index_list('conversation')").fetchall()
    history_index = next(row for row in indexes if row[1] == "idx_conversation_available_history")
    assert history_index[2] == 0
    assert history_index[4] == 1
    columns = database.execute("PRAGMA index_info('idx_conversation_available_history')").fetchall()
    assert [column[2] for column in columns] == ["tenantid", "sessionid", "created_date"]
    sql = database.execute(
        "SELECT sql FROM sqlite_master WHERE name = ?",
        ("idx_conversation_available_history",),
    ).fetchone()[0]
    assert "WHERE is_active_data = TRUE" in sql
