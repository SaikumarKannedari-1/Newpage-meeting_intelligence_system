"""Apply the supplied SQLite schema and explicitly reset local databases with a backup."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

SCHEMA_PATH = Path(__file__).resolve().parents[3] / "sql" / "meeting_schema.sql"


def schema_sql() -> str:
    """Read the canonical schema without modifying its constraints, indexes, or defaults."""
    return SCHEMA_PATH.read_text(encoding="utf-8")


def schema_signature(connection: sqlite3.Connection) -> list[tuple]:
    """Describe application tables, indexes, triggers, and views without reading stored content."""
    rows = connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ).fetchall()
    return [(kind, name, table, " ".join((sql or "").split())) for kind, name, table, sql in rows]


def initialize_schema(connection: sqlite3.Connection) -> None:
    """Initialize an empty database or verify an existing schema without dropping any data."""
    existing = schema_signature(connection)
    if not existing:
        connection.executescript(schema_sql())
        return
    with closing(sqlite3.connect(":memory:")) as expected:
        expected.executescript(schema_sql())
        if existing != schema_signature(expected):
            differences = schema_differences(connection, expected)
            raise RuntimeError(
                "SQLite schema mismatch: " + "; ".join(differences) + ". "
                "Run scripts/migrate_sqlite_schema.py explicitly after stopping the API; "
                "no existing data was changed."
            )


def schema_differences(actual: sqlite3.Connection, expected: sqlite3.Connection) -> list[str]:
    """Identify missing objects, unexpected objects, and column/default/constraint differences."""
    actual_objects = {(row[0], row[1]): row[3] for row in schema_signature(actual)}
    expected_objects = {(row[0], row[1]): row[3] for row in schema_signature(expected)}
    differences = [
        f"missing {kind} {name}"
        for kind, name in sorted(expected_objects.keys() - actual_objects.keys())
    ]
    differences.extend(
        f"unexpected {kind} {name}"
        for kind, name in sorted(actual_objects.keys() - expected_objects.keys())
    )
    for kind, name in sorted(expected_objects.keys() & actual_objects.keys()):
        if actual_objects[(kind, name)] == expected_objects[(kind, name)]:
            continue
        if kind == "table":
            quoted = '"' + name.replace('"', '""') + '"'
            actual_columns = {
                row[1]: tuple(row[2:]) for row in actual.execute(f"PRAGMA table_info({quoted})")
            }
            expected_columns = {
                row[1]: tuple(row[2:]) for row in expected.execute(f"PRAGMA table_info({quoted})")
            }
            for column in sorted(expected_columns.keys() - actual_columns.keys()):
                differences.append(f"{name}.{column} missing")
            for column in sorted(actual_columns.keys() - expected_columns.keys()):
                differences.append(f"{name}.{column} unexpected")
            for column in sorted(expected_columns.keys() & actual_columns.keys()):
                if expected_columns[column] != actual_columns[column]:
                    differences.append(
                        f"{name}.{column} type/nullability/default/key differs: expected {expected_columns[column]}, actual {actual_columns[column]}"
                    )
        differences.append(f"{kind} {name} definition or constraints differ")
    return differences


def schema_statements() -> list[str]:
    """Return canonical DDL statements for an existing migration transaction without nested commits."""
    statements, buffer = [], ""
    for line in schema_sql().splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            sql = "\n".join(
                part for part in buffer.splitlines() if not part.lstrip().startswith("--")
            )
            if sql.strip().upper() not in {"BEGIN;", "COMMIT;"}:
                statements.append(buffer)
            buffer = ""
    if buffer.strip():
        raise ValueError("The canonical schema contains an incomplete SQL statement.")
    return statements


def reset_database(database_path: Path) -> Path:
    """Back up a file-backed SQLite database and replace its tables in one DDL transaction."""
    database_path = database_path.resolve()
    if not database_path.is_file():
        raise FileNotFoundError(
            "The SQLite database does not exist; refusing to reset another path."
        )
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    backup_path = database_path.with_name(
        f"{database_path.stem}.backup-{stamp}-{uuid4().hex[:8]}.sqlite3"
    )
    connection = sqlite3.connect(database_path, timeout=10)
    try:
        with sqlite3.connect(backup_path) as backup:
            connection.backup(backup)
        backup_path.chmod(0o600)
        objects = connection.execute(
            "SELECT type, name FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY CASE type WHEN 'view' THEN 0 ELSE 1 END, name"
        ).fetchall()
        drops = "\n".join(
            f'DROP {kind.upper()} "{name.replace(chr(34), chr(34) * 2)}";' for kind, name in objects
        )
        script = schema_sql().replace("BEGIN;", "BEGIN IMMEDIATE;\n" + drops, 1)
        connection.execute("PRAGMA foreign_keys=OFF")
        try:
            connection.executescript(script)
        except sqlite3.Error:
            connection.rollback()
            raise
        finally:
            connection.execute("PRAGMA foreign_keys=ON")
        initialize_schema(connection)
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError(f"SQLite integrity check failed. Restore backup {backup_path.name}.")
        return backup_path
    finally:
        connection.close()
