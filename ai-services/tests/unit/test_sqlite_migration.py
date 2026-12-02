"""Exercise data-preserving conversion of recognized legacy SQLite databases."""

import json
import sqlite3
from contextlib import closing
from uuid import uuid4

import pytest

from ai_services.storage import migrate_sqlite
from ai_services.storage.conversations import ConversationStore
from ai_services.storage.migrate_sqlite import migrate_database


@pytest.fixture
def legacy_database(tmp_path):
    """Create the former thread/message/file layout with real IDs, content, and a standalone exchange."""
    path = tmp_path / "legacy.sqlite3"
    chat, message, file_id, old_exchange = [str(uuid4()) for _ in range(4)]
    stamp = "2026-12-02T10:00:00.000000Z"
    turns = [
        {
            "id": f"{file_id}-r1-line-1",
            "speaker": "Alice",
            "timestamp": "09:12",
            "text": "Keep the review notes.",
        }
    ]
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            "CREATE TABLE conversations(id TEXT PRIMARY KEY,title TEXT,created_at TEXT,updated_at TEXT);"
            "CREATE TABLE conversation_messages(id TEXT PRIMARY KEY,conversation_id TEXT,content TEXT,created_at TEXT);"
            "CREATE TABLE conversation_files(id TEXT PRIMARY KEY,conversation_id TEXT,filename TEXT,size_bytes INTEGER,text TEXT,title TEXT,date TEXT,turns_json TEXT,created_at TEXT);"
            "CREATE TABLE conversation(id TEXT PRIMARY KEY,sessionid TEXT,tenantid TEXT,input TEXT,output TEXT,conversation_type TEXT,created_by TEXT,updated_by TEXT,created_date TEXT,updated_date TEXT,is_active_data BOOLEAN,entityid TEXT,metadata TEXT);"
        )
        connection.execute(
            "INSERT INTO conversations VALUES(?,?,?,?)", (chat, "Review thread", stamp, stamp)
        )
        connection.execute(
            "INSERT INTO conversation_messages VALUES(?,?,?,?)",
            (message, chat, "What changed?", stamp),
        )
        text = "[09:12] Alice: Keep the review notes."
        connection.execute(
            "INSERT INTO conversation_files VALUES(?,?,?,?,?,?,?,?,?)",
            (
                file_id,
                chat,
                "review.txt",
                len(text.encode()),
                text,
                "Review",
                "2026-12-02",
                json.dumps(turns),
                stamp,
            ),
        )
        connection.execute(
            "INSERT INTO conversation VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                old_exchange,
                str(uuid4()),
                "another-tenant",
                "Old question",
                "Old answer",
                "qa",
                "user",
                "user",
                stamp,
                stamp,
                1,
                "entity",
                '{"retained":true}',
            ),
        )
        connection.commit()
    return path, {
        "chat": chat,
        "message": message,
        "file": file_id,
        "exchange": old_exchange,
        "turns": turns,
    }


def test_migration_preserves_data_ids_preview_and_backup(legacy_database):
    """Keep all real exchanges, attachment coordinates, session titles, and a recoverable original database."""
    path, ids = legacy_database
    result = migrate_database(path)
    assert result["status"] == "migrated"
    assert result["sessions"] == 1
    assert result["exchanges"] == 2
    assert result["meetings"] == 1
    with closing(sqlite3.connect(result["backup"])) as backup:
        assert (
            backup.execute("SELECT content FROM conversation_messages").fetchone()[0]
            == "What changed?"
        )
        assert backup.execute("SELECT entityid FROM conversation").fetchone()[0] == "entity"
    store = ConversationStore(f"sqlite:///{path}")
    try:
        assert store.get(ids["chat"])["title"] == "Review thread"
        assert store.get(ids["chat"])["messages"][0]["id"] == ids["message"]
        file = store.get_file(ids["chat"], ids["file"])
        assert file["turns"] == ids["turns"]
        assert file["title"] == "Review"
        assert file["date"] == "2026-12-02"
        assert file["ingestionStatus"] == "pending"
        assert (
            store.artifacts.read(store.artifacts.meeting_key(ids["file"]))[
                "originalSourceAvailable"
            ]
            is False
        )
        with store._connection() as connection:
            assert {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            } == {"meeting", "conversation"}
            assert (
                connection.execute(
                    "SELECT output FROM conversation WHERE id=?", (ids["exchange"],)
                ).fetchone()[0]
                == "Old answer"
            )
        archives = list(store.artifacts.root.glob("legacy/conversation/*.json"))
        assert len(archives) == 1
        assert json.loads(archives[0].read_text())["metadata"] == '{"retained":true}'
    finally:
        store.engine.dispose()
    assert migrate_database(path) == {"status": "already_current", "backup": None}


def test_failed_migration_rolls_back_ddl_and_retains_old_database(legacy_database, monkeypatch):
    """Roll back tables and remove staged artifacts if copying records fails after DDL conversion."""
    path, _ = legacy_database

    def fail_copy(*args, **kwargs):
        """Fail after canonical tables have been created to test transactional rollback."""
        raise RuntimeError("simulated migration failure")

    monkeypatch.setattr(migrate_sqlite, "_copy_exchanges", fail_copy)
    with pytest.raises(RuntimeError, match="simulated"):
        migrate_database(path)
    assert not path.with_suffix(".files").exists()
    with closing(sqlite3.connect(path)) as connection:
        assert (
            connection.execute("SELECT title FROM conversations").fetchone()[0] == "Review thread"
        )
        assert (
            connection.execute("SELECT name FROM sqlite_master WHERE name='meeting'").fetchone()
            is None
        )
        assert connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert len(list(path.parent.glob("*.backup-*.sqlite3"))) == 1


def test_unrecognized_tables_prevent_migration(legacy_database):
    """Refuse to drop unknown application tables and preserve all records for manual review."""
    path, _ = legacy_database
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE unrelated(id TEXT)")
        connection.commit()
    with pytest.raises(ValueError, match="unrelated"):
        migrate_database(path)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT count(*) FROM conversations").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM unrelated").fetchone()[0] == 0


def test_existing_artifact_directory_is_never_overwritten(legacy_database):
    """Protect artifacts from an earlier/manual attempt instead of guessing which files are disposable."""
    path, _ = legacy_database
    folder = path.with_suffix(".files")
    folder.mkdir()
    (folder / "keep.txt").write_text("preserve")
    with pytest.raises(FileExistsError, match="already exists"):
        migrate_database(path)
    assert (folder / "keep.txt").read_text() == "preserve"
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT count(*) FROM conversations").fetchone()[0] == 1


def test_schema_constraint_mismatch_is_precise_and_non_destructive(tmp_path):
    """Reject an apparently matching table whose actual CHECK constraints differ from the supplied DDL."""
    from ai_services.storage.sqlite_schema import initialize_schema, schema_sql

    path = tmp_path / "wrong.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript(
            schema_sql().replace(
                "CHECK (length(trim(meeting_name)) > 0)", "CHECK (length(trim(meeting_name)) > 1)"
            )
        )
        with pytest.raises(RuntimeError, match="table meeting definition or constraints differ"):
            initialize_schema(connection)
        assert connection.execute("SELECT count(*) FROM meeting").fetchone()[0] == 0
