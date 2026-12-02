"""Verify exact supplied DDL, safe initialization, backup, and atomic schema replacement."""

import sqlite3
from contextlib import closing

import pytest

from ai_services.storage import sqlite_schema
from ai_services.storage.sqlite_schema import (
    initialize_schema,
    reset_database,
    schema_signature,
    schema_sql,
)


@pytest.fixture
def database():
    """Create an isolated database with the supplied meeting and conversation tables."""
    with closing(sqlite3.connect(":memory:")) as connection:
        initialize_schema(connection)
        yield connection


def test_exact_tables_and_safe_repeat_initialization(database):
    """Create only the requested tables and preserve existing rows when initialization repeats."""
    assert [
        row[0]
        for row in database.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
    ] == ["conversation", "meeting"]
    database.execute(
        "INSERT INTO conversation(id,tenantid,sessionid,created_by,updated_by) VALUES('c','t','s','u','u')"
    )
    database.commit()
    initialize_schema(database)
    assert database.execute("SELECT count(*) FROM conversation").fetchone()[0] == 1


def test_reset_preserves_backup_and_replaces_all_legacy_tables(tmp_path):
    """Keep a restorable copy of legacy rows before replacing the live schema exactly."""
    path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "CREATE TABLE conversations(id TEXT PRIMARY KEY); INSERT INTO conversations VALUES('old'); CREATE TABLE conversation_messages(id TEXT); CREATE TABLE conversation_files(id TEXT); CREATE TABLE conversation(old_column TEXT);"
        )
    backup = reset_database(path)
    assert backup.is_file()
    assert backup.stat().st_mode & 0o777 == 0o600
    with closing(sqlite3.connect(backup)) as old:
        assert old.execute("SELECT id FROM conversations").fetchone()[0] == "old"
    with (
        closing(sqlite3.connect(path)) as replaced,
        closing(sqlite3.connect(":memory:")) as expected,
    ):
        expected.executescript(schema_sql())
        assert schema_signature(replaced) == schema_signature(expected)
        assert replaced.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_invalid_reset_rolls_back_dropped_tables(tmp_path, monkeypatch):
    """Retain legacy tables if replacement DDL fails midway through the reset transaction."""
    path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "CREATE TABLE legacy(id TEXT); INSERT INTO legacy VALUES('preserved');"
        )

    def invalid_schema() -> str:
        """Fail after a valid CREATE to exercise rollback of all preceding DDL."""
        return "BEGIN; CREATE TABLE replacement(id TEXT); INVALID SQL; COMMIT;"

    monkeypatch.setattr(sqlite_schema, "schema_sql", invalid_schema)
    with pytest.raises(sqlite3.Error):
        reset_database(path)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT id FROM legacy").fetchone()[0] == "preserved"
        assert (
            connection.execute("SELECT name FROM sqlite_master WHERE name='replacement'").fetchone()
            is None
        )


def test_initializer_rejects_legacy_schema_without_dropping_data():
    """Require an explicit reset rather than silently destroying incompatible tables at startup."""
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE legacy(id TEXT)")
        with pytest.raises(RuntimeError, match="explicitly"):
            initialize_schema(connection)
        assert connection.execute("SELECT count(*) FROM legacy").fetchone()[0] == 0


def test_reset_rejects_missing_file(tmp_path):
    """Avoid creating or resetting an unintended database when the supplied path is wrong."""
    with pytest.raises(FileNotFoundError):
        reset_database(tmp_path / "missing.sqlite3")


@pytest.mark.parametrize("audience", [None, "[]", '["Alice", "Bob"]'])
def test_meeting_accepts_only_json_arrays(database, audience):
    """Accept absent or JSON-array participant metadata under the supplied CHECK constraint."""
    database.execute(
        "INSERT INTO meeting(meeting_id,tenantid,sessionid,meeting_name,source_filename,upload_request_id,created_by,updated_by,audience) VALUES('m','t','s','Review','review.txt','request','u','u',?)",
        (audience,),
    )


@pytest.mark.parametrize("audience", ["{broken", "{}", '"Alice"', "123", "null"])
def test_meeting_rejects_invalid_audience(database, audience):
    """Reject malformed JSON and valid values that are not arrays."""
    with pytest.raises(sqlite3.IntegrityError):
        database.execute(
            "INSERT INTO meeting(meeting_id,tenantid,sessionid,meeting_name,source_filename,upload_request_id,created_by,updated_by,audience) VALUES('m','t','s','Review','review.txt','request','u','u',?)",
            (audience,),
        )


@pytest.mark.parametrize("duration", [-1, 1.5, "bad"])
def test_duration_constraint(database, duration):
    """Reject negative and noninteger meeting durations."""
    with pytest.raises(sqlite3.IntegrityError):
        database.execute(
            "INSERT INTO meeting(meeting_id,tenantid,sessionid,meeting_name,source_filename,upload_request_id,created_by,updated_by,meeting_duration_seconds) VALUES('m','t','s','Review','review.txt','request','u','u',?)",
            (duration,),
        )


def test_upload_request_is_unique_within_tenant_and_session(database):
    """Enforce the exact tenant/session/upload idempotency constraint."""
    sql = "INSERT INTO meeting(meeting_id,tenantid,sessionid,meeting_name,source_filename,upload_request_id,created_by,updated_by) VALUES(?,?,?,'Review','review.txt','request','u','u')"
    database.execute(sql, ("one", "tenant", "session"))
    with pytest.raises(sqlite3.IntegrityError):
        database.execute(sql, ("two", "tenant", "session"))
    database.execute(sql, ("three", "different-tenant", "session"))
