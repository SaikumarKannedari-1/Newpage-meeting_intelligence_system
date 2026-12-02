"""Migrate the recognized legacy SQLite layout without dropping unconverted application data."""

import json
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ai_services.storage.artifacts import ArtifactStore
from ai_services.storage.meeting_records import (
    LOCAL_ACTOR_ID,
    LOCAL_TENANT_ID,
    insert_meeting,
    meeting_values,
)
from ai_services.storage.sqlite_schema import (
    initialize_schema,
    schema_signature,
    schema_sql,
    schema_statements,
)

LEGACY_COLUMNS = {
    "conversations": {"id", "title", "created_at", "updated_at"},
    "conversation_messages": {"id", "conversation_id", "content", "created_at"},
    "conversation_files": {
        "id",
        "conversation_id",
        "filename",
        "size_bytes",
        "text",
        "title",
        "date",
        "turns_json",
        "created_at",
    },
}
EXCHANGE_COLUMNS = {
    "id",
    "sessionid",
    "tenantid",
    "input",
    "output",
    "conversation_type",
    "created_by",
    "updated_by",
    "created_date",
    "updated_date",
    "is_active_data",
}
OLD_EXTRA_COLUMNS = {"entityid", "entitytype", "optionsid", "metadata"}


def _legacy_rows(connection: sqlite3.Connection) -> dict[str, list[dict]]:
    """Validate the known legacy columns and reject unexpected tables, views, or triggers."""
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    if not {"conversations", "conversation_messages"}.issubset(tables):
        raise ValueError(
            "Unrecognized SQLite layout: expected legacy conversations and conversation_messages tables."
        )
    unexpected = tables - set(LEGACY_COLUMNS) - {"conversation"}
    if unexpected:
        raise ValueError(
            "Unrecognized SQLite tables: " + ", ".join(sorted(unexpected)) + "; no data changed."
        )
    objects = connection.execute(
        "SELECT type,name FROM sqlite_master WHERE type IN ('view','trigger')"
    ).fetchall()
    if objects:
        raise ValueError(
            "Legacy database contains views or triggers; review them before migration."
        )
    rows = {}
    for table in sorted(tables):
        columns = {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}
        expected = LEGACY_COLUMNS.get(table, EXCHANGE_COLUMNS)
        allowed = expected | (OLD_EXTRA_COLUMNS if table == "conversation" else set())
        missing, extra = expected - columns, columns - allowed
        if missing or extra:
            raise ValueError(
                f"Legacy table {table} column mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}."
            )
        rows[table] = [dict(row) for row in connection.execute(f'SELECT * FROM "{table}"')]
    return rows


def _stage_artifacts(rows: dict, root: Path, tenant_id: str) -> list[dict]:
    """Preserve empty sessions and complete extracted previews before any legacy tables are removed."""
    artifacts = ArtifactStore(root, tenant_id)
    parents = {row["id"]: row for row in rows["conversations"]}
    for row in parents.values():
        artifacts.write(
            artifacts.session_key(row["id"]),
            {
                "id": row["id"],
                "tenantid": artifacts.tenant_id,
                "title": row["title"],
                "createdAt": row["created_at"],
                "updatedAt": row["updated_at"],
                "isActive": True,
            },
        )
    meetings = []
    for row in rows.get("conversation_files", []):
        if row["conversation_id"] not in parents:
            raise ValueError(
                "An extracted attachment has no legacy parent session; migration stopped."
            )
        turns = json.loads(row["turns_json"])
        if not isinstance(turns, list) or not turns:
            raise ValueError("A legacy attachment has invalid turn metadata; migration stopped.")
        item = {
            "id": row["id"],
            "filename": row["filename"],
            "sizeBytes": row["size_bytes"],
            "title": row["title"],
            "date": row["date"],
            "text": row["text"],
            "turns": turns,
            "artifactKind": "legacy-extracted-preview",
            "originalSourceAvailable": False,
        }
        key = artifacts.meeting_key(row["id"])
        artifacts.write(key, item)
        meetings.append(
            meeting_values(
                item,
                row["conversation_id"],
                artifacts.tenant_id,
                LOCAL_ACTOR_ID,
                key,
                row["created_at"],
            )
        )
    for row in rows.get("conversation", []):
        if set(row) - EXCHANGE_COLUMNS:
            key = "legacy/conversation/" + sha256(row["id"].encode()).hexdigest() + ".json"
            artifacts.write(key, row)
    return meetings


def _copy_exchanges(connection: sqlite3.Connection, rows: dict, tenant_id: str) -> int:
    """Copy actual messages and existing exchanges without creating session placeholder rows."""
    count = 0
    columns = sorted(EXCHANGE_COLUMNS)
    statement = f"INSERT INTO conversation ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})"
    parent_ids = {row["id"] for row in rows["conversations"]}
    for message in rows["conversation_messages"]:
        if message["conversation_id"] not in parent_ids:
            raise ValueError("A legacy message has no parent session; migration stopped.")
        row = {
            "id": message["id"],
            "sessionid": message["conversation_id"],
            "tenantid": tenant_id,
            "input": message["content"],
            "output": None,
            "conversation_type": "user",
            "created_by": LOCAL_ACTOR_ID,
            "updated_by": LOCAL_ACTOR_ID,
            "created_date": message["created_at"],
            "updated_date": message["created_at"],
            "is_active_data": 1,
        }
        connection.execute(statement, [row[column] for column in columns])
        count += 1
    for row in rows.get("conversation", []):
        connection.execute(statement, [row[column] for column in columns])
        count += 1
    return count


def migrate_database(database_path: Path, *, tenant_id: str = LOCAL_TENANT_ID) -> dict:
    """Back up and atomically convert a stopped service's recognized legacy database exactly once."""
    path = database_path.resolve()
    if not path.is_file():
        raise FileNotFoundError(
            "The SQLite database does not exist; refusing to create another path."
        )
    tenant_id = ArtifactStore(path.with_suffix(".files"), tenant_id).tenant_id
    destination = path.with_suffix(".files")
    with closing(sqlite3.connect(path, timeout=10)) as connection:
        connection.row_factory = sqlite3.Row
        with closing(sqlite3.connect(":memory:")) as expected:
            expected.executescript(schema_sql())
            if schema_signature(connection) == schema_signature(expected):
                return {"status": "already_current", "backup": None}
        connection.execute("PRAGMA foreign_keys=OFF")
        connection.execute("BEGIN IMMEDIATE")
        published = False
        try:
            rows = _legacy_rows(connection)
            if destination.exists():
                raise FileExistsError(
                    "The migration artifact directory already exists; review it before retrying."
                )
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup_path = path.with_name(f"{path.stem}.backup-{stamp}-{uuid4().hex[:8]}.sqlite3")
            # A separate reader can back up the committed snapshot while this reserved lock excludes writers.
            with (
                closing(sqlite3.connect(path)) as reader,
                closing(sqlite3.connect(backup_path)) as backup,
            ):
                reader.backup(backup)
            backup_path.chmod(0o600)
            with TemporaryDirectory(prefix=".meeting-migration-", dir=path.parent) as temporary:
                staged = Path(temporary) / "artifacts"
                staged.mkdir(mode=0o700)
                meetings = _stage_artifacts(rows, staged, tenant_id)
                for table in (
                    "conversation_files",
                    "conversation_messages",
                    "conversations",
                    "conversation",
                ):
                    if table in rows:
                        connection.execute(f'DROP TABLE "{table}"')
                for statement in schema_statements():
                    connection.execute(statement)
                exchanges = _copy_exchanges(connection, rows, tenant_id)
                for meeting in meetings:
                    insert_meeting(connection, meeting)
                if (
                    connection.execute("SELECT count(*) FROM conversation").fetchone()[0]
                    != exchanges
                ):
                    raise RuntimeError(
                        "Conversation row count changed unexpectedly during migration."
                    )
                if connection.execute("SELECT count(*) FROM meeting").fetchone()[0] != len(
                    meetings
                ):
                    raise RuntimeError("Meeting row count changed unexpectedly during migration.")
                initialize_schema(connection)
                if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise RuntimeError("SQLite integrity check failed during migration.")
                os.replace(staged, destination)
                published = True
                connection.commit()
            return {
                "status": "migrated",
                "backup": str(backup_path),
                "sessions": len(rows["conversations"]),
                "exchanges": exchanges,
                "meetings": len(meetings),
            }
        except BaseException:
            connection.rollback()
            if published:
                shutil.rmtree(destination)
            raise
