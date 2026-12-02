"""Persist sessions, real message exchanges, and attachments using the canonical SQLite schema."""

import logging
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from sqlalchemy import create_engine, event
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool
from werkzeug.exceptions import BadRequest, Conflict, Gone, RequestEntityTooLarge

from ai_services.config.sqlite import SQLiteSettings
from ai_services.ingestion.transcripts import MAX_FILES, MAX_TOTAL_BYTES
from ai_services.observability.diagnostics import log_failure
from ai_services.storage.artifacts import ArtifactStore
from ai_services.storage.meeting_records import (
    LOCAL_ACTOR_ID,
    LOCAL_TENANT_ID,
    file_response,
    insert_meeting,
    meeting_payload,
    meeting_values,
)
from ai_services.storage.sqlite_schema import initialize_schema
from ai_services.storage.uploads import StagedUpload, stage_uploads

logger = logging.getLogger(__name__)


def utc_timestamp() -> str:
    """Return sortable UTC audit timestamps with an explicit timezone marker."""
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


class ConversationStore:
    """Use SQLite for real records and scoped JSON files for empty-session metadata and previews."""

    def __init__(
        self,
        database_url: str,
        *,
        tenant_id: str = LOCAL_TENANT_ID,
        actor_id: str = LOCAL_ACTOR_ID,
        timeout: float = 10.0,
    ):
        """Initialize canonical storage with a validated lock timeout and preserve existing data."""
        self.timeout = SQLiteSettings.from_config({"SQLITE_TIMEOUT": timeout}).timeout
        options = {"connect_args": {"check_same_thread": False, "timeout": self.timeout}}
        if database_url in {"sqlite://", "sqlite:///:memory:"}:
            options["poolclass"] = StaticPool
        self.engine = create_engine(database_url, **options)
        if self.engine.dialect.name != "sqlite":
            self.engine.dispose()
            raise ValueError("Meeting storage requires a SQLite DATABASE_URL.")
        event.listen(self.engine, "connect", self._configure_sqlite)
        self._memory_lock = threading.RLock()
        self._temporary = None
        self.in_memory = self.engine.url.database in {None, "", ":memory:"}
        if self.in_memory:
            self._temporary = TemporaryDirectory(prefix="meeting-storage-")
            root = Path(self._temporary.name)
        else:
            database = Path(self.engine.url.database).resolve()
            database.parent.mkdir(parents=True, exist_ok=True)
            root = database.with_suffix(".files")
        self.artifacts = ArtifactStore(root, tenant_id)
        self.tenant_id = self.artifacts.tenant_id
        self.actor_id = actor_id
        try:
            with self._connection() as connection:
                initialize_schema(connection)
        except Exception:
            self.engine.dispose()
            raise

    def _configure_sqlite(self, connection, connection_record) -> None:
        """Enable foreign keys and apply the configured lock timeout to every pooled connection."""
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute(f"PRAGMA busy_timeout={max(1, int(self.timeout * 1000))}")

    @contextmanager
    def _connection(self, *, write: bool = False, operation: str = "storage"):
        """Manage short transactions and diagnose connect/begin/execute/commit failures without SQL values."""
        with self._memory_lock:
            pooled = None
            connection = None
            phase = "connect"
            started = perf_counter()
            try:
                pooled = self.engine.raw_connection()
                connection = pooled.driver_connection
                connection.row_factory = sqlite3.Row
                if write:
                    phase = "begin_immediate"
                    connection.execute("BEGIN IMMEDIATE")
                phase = "execute"
                yield connection
                if write:
                    phase = "commit"
                    connection.commit()
            except BaseException as error:
                if isinstance(error, (sqlite3.Error, SQLAlchemyError)):
                    log_failure(
                        logger,
                        "sqlite.transaction_failed",
                        error,
                        operation=operation,
                        phase=phase,
                        write=write,
                        duration_ms=f"{(perf_counter() - started) * 1000:.2f}",
                        timeout_s=self.timeout,
                    )
                if write and connection is not None:
                    try:
                        connection.rollback()
                    except sqlite3.Error as rollback_error:
                        log_failure(
                            logger, "sqlite.rollback_failed", rollback_error, operation=operation
                        )
                raise
            finally:
                if pooled is not None:
                    pooled.close()

    def has_new_uploads(self, session_id: str, request_ids: list[str]) -> bool:
        """Identify new scoped requests before remote checks without holding a write transaction."""
        with self._connection(operation="check_upload_request_ids") as connection:
            return any(
                connection.execute(
                    "SELECT 1 FROM meeting WHERE tenantid=? AND sessionid=? AND upload_request_id=?",
                    (self.tenant_id, session_id, request_id),
                ).fetchone()
                is None
                for request_id in request_ids
            )

    @staticmethod
    def _metadata(record: dict) -> dict:
        """Expose the established four-field chat metadata contract without private scope flags."""
        return {key: record[key] for key in ("id", "title", "createdAt", "updatedAt")}

    def _session_record(self, connection, session_id: str) -> dict | None:
        """Resolve owned session metadata or derive it from existing canonical rows."""
        record = self.artifacts.read(self.artifacts.session_key(session_id))
        if record is not None:
            return (
                record
                if record.get("isActive", True) and record.get("tenantid") == self.tenant_id
                else None
            )
        rows = connection.execute(
            "SELECT created_date, updated_date, input AS title FROM conversation "
            "WHERE tenantid=? AND sessionid=? AND is_active_data=TRUE "
            "UNION ALL SELECT created_date, updated_date, meeting_name AS title FROM meeting "
            "WHERE tenantid=? AND sessionid=? AND is_active_data=TRUE ORDER BY created_date",
            (self.tenant_id, session_id, self.tenant_id, session_id),
        ).fetchall()
        if not rows:
            return None
        return {
            "id": session_id,
            "tenantid": self.tenant_id,
            "isActive": True,
            "title": (rows[0]["title"] or "New conversation")[:160],
            "createdAt": min(row["created_date"] for row in rows),
            "updatedAt": max(row["updated_date"] for row in rows),
        }

    def _touch(self, record: dict, **changes) -> dict:
        """Save session-only metadata without inventing a chat exchange in SQLite."""
        result = {**record, **changes, "updatedAt": utc_timestamp()}
        self.artifacts.write(self.artifacts.session_key(record["id"]), result)
        return result

    def create(
        self, title: str, files: list[dict] | None = None, *, session_id: str | None = None
    ) -> dict:
        """Create or resume a stable chat session and resolve uploads without placeholder exchanges."""
        identifier = session_id or str(uuid4())
        timestamp = utc_timestamp()
        created_keys = []
        new_session = False
        try:
            with stage_uploads(self.artifacts, files or []) as staged:
                with self._connection(write=True, operation="create_conversation") as connection:
                    record = self._session_record(connection, identifier)
                    if record is None:
                        tombstone = self.artifacts.read(self.artifacts.session_key(identifier))
                        existing_rows = connection.execute(
                            "SELECT 1 FROM meeting WHERE tenantid=? AND sessionid=? UNION ALL "
                            "SELECT 1 FROM conversation WHERE tenantid=? AND sessionid=? LIMIT 1",
                            (self.tenant_id, identifier, self.tenant_id, identifier),
                        ).fetchone()
                        if tombstone is not None or existing_rows:
                            raise Gone("This session was deleted. Start a new conversation.")
                        record = {
                            "id": identifier,
                            "tenantid": self.tenant_id,
                            "title": title,
                            "createdAt": timestamp,
                            "updatedAt": timestamp,
                            "isActive": True,
                        }
                        new_session = True
                    results = self._store_files(connection, identifier, staged, created_keys)
                    if new_session:
                        self.artifacts.write(self.artifacts.session_key(identifier), record)
                    elif created_keys:
                        self._touch(record)
                result = self.get(identifier)
                if files:
                    result["files"] = results
                return result
        except BaseException:
            self._cleanup(created_keys)
            if new_session:
                with self._connection() as connection:
                    referenced = connection.execute(
                        "SELECT 1 FROM meeting WHERE tenantid=? AND sessionid=? LIMIT 1",
                        (self.tenant_id, identifier),
                    ).fetchone()
                if referenced is None:
                    self.artifacts.remove(self.artifacts.session_key(identifier))
            raise

    def _cleanup(self, keys: list[str]) -> None:
        """Remove rolled-back publications while preserving files referenced by a committed meeting."""
        if not keys:
            return
        try:
            with self._connection() as connection:
                rows = connection.execute(
                    "SELECT meeting_id,source_key FROM meeting WHERE tenantid=? AND source_key IN ("
                    + ",".join("?" for _ in keys)
                    + ")",
                    (self.tenant_id, *keys),
                ).fetchall()
            protected = set()
            for row in rows:
                protected.update(
                    (
                        row["source_key"],
                        self.artifacts.meeting_key(row["meeting_id"]),
                        self.artifacts.receipt_key(row["meeting_id"]),
                    )
                )
            for key in keys:
                if key not in protected:
                    self.artifacts.remove(key)
        except sqlite3.Error:
            logger.warning(
                "Upload cleanup deferred because storage could not confirm committed source references."
            )

    def _store_files(
        self, connection, session_id: str, staged: list[StagedUpload], created_keys: list[str]
    ) -> list[dict]:
        """Resolve scoped request IDs first, enforce only incremental limits, and publish new attachments."""
        existing = {}
        for upload in staged:
            request_id = upload.item["uploadRequestId"]
            row = connection.execute(
                "SELECT * FROM meeting WHERE tenantid=? AND sessionid=? AND upload_request_id=?",
                (self.tenant_id, session_id, request_id),
            ).fetchone()
            if row is None:
                continue
            if not row["is_active_data"]:
                raise Gone(
                    "This upload belongs to a deleted attachment and cannot be restored by retrying."
                )
            payload = meeting_payload(dict(row), self.artifacts, include_text=False)
            if (
                payload.get("uploadFingerprint")
                and payload["uploadFingerprint"] != upload.fingerprint
            ):
                raise Conflict(
                    "This uploadRequestId was already used for different file content or metadata. Restore the original selection or select a new file."
                )
            existing[request_id] = dict(row)
        new = [upload for upload in staged if upload.item["uploadRequestId"] not in existing]
        self._check_limits(connection, session_id, [upload.item for upload in new])
        results = []
        for upload in staged:
            row = existing.get(upload.item["uploadRequestId"])
            if row is None:
                upload.publish(self.artifacts, created_keys)
                row = meeting_values(
                    upload.item,
                    session_id,
                    self.tenant_id,
                    self.actor_id,
                    upload.source_key,
                    utc_timestamp(),
                )
                insert_meeting(connection, row)
            logger.info(
                "upload.attachment_resolved phase=WRITE_PENDING meeting_id=%s upload_request_id=%s session_id=%s source_key=%s reused=%s",
                row["meeting_id"],
                upload.item["uploadRequestId"],
                session_id,
                row["source_key"],
                upload.item["uploadRequestId"] in existing,
            )
            results.append(file_response(row, self.artifacts))
        return results

    def _check_limits(self, connection, session_id: str, files: list[dict]) -> None:
        """Count only new attachments after deduplication while holding the SQLite write lock."""
        if not files:
            return
        rows = connection.execute(
            "SELECT * FROM meeting WHERE tenantid=? AND sessionid=? AND is_active_data=TRUE",
            (self.tenant_id, session_id),
        ).fetchall()
        if len(rows) + len(files) > MAX_FILES:
            raise BadRequest(
                "A conversation can contain at most 10 files, including previous uploads."
            )
        size = sum(
            meeting_payload(dict(row), self.artifacts, include_text=False)["sizeBytes"]
            for row in rows
        )
        if size + sum(item["sizeBytes"] for item in files) > MAX_TOTAL_BYTES:
            raise RequestEntityTooLarge(
                "A conversation can contain at most 15 MB of files, including previous uploads."
            )

    def add_files(self, conversation_id: str, files: list[dict]) -> list[dict] | None:
        """Append or replay attachments in one scoped transaction and clean unused staging files."""
        created_keys = []
        try:
            with (
                stage_uploads(self.artifacts, files) as staged,
                self._connection(write=True, operation="attach_transcripts") as connection,
            ):
                record = self._session_record(connection, conversation_id)
                if record is None:
                    return None
                result = self._store_files(connection, conversation_id, staged, created_keys)
                if created_keys:
                    self._touch(record)
                return result
        except BaseException:
            self._cleanup(created_keys)
            raise

    def list_files(self, conversation_id: str) -> list[dict] | None:
        """List only active attachments in the backend tenant and requested session."""
        with self._connection() as connection:
            if self._session_record(connection, conversation_id) is None:
                return None
            rows = connection.execute(
                "SELECT * FROM meeting WHERE tenantid=? AND sessionid=? AND is_active_data=TRUE "
                "ORDER BY created_date, meeting_id",
                (self.tenant_id, conversation_id),
            )
            return [file_response(dict(row), self.artifacts, include_text=False) for row in rows]

    def get_file(self, conversation_id: str, file_id: str) -> dict | None:
        """Read an attachment only when both its tenant and active session match."""
        with self._connection() as connection:
            if self._session_record(connection, conversation_id) is None:
                return None
            row = connection.execute(
                "SELECT * FROM meeting WHERE tenantid=? AND sessionid=? AND meeting_id=? AND is_active_data=TRUE",
                (self.tenant_id, conversation_id, file_id),
            ).fetchone()
            return file_response(dict(row), self.artifacts) if row else None

    def list(self, limit: int, offset: int) -> dict:
        """Combine empty-session manifests and canonical rows into a stable scoped chat listing."""
        with self._connection() as connection:
            ids = {row["id"] for row in self.artifacts.sessions()}
            ids.update(
                row[0]
                for row in connection.execute(
                    "SELECT sessionid FROM conversation WHERE tenantid=? AND is_active_data=TRUE "
                    "UNION SELECT sessionid FROM meeting WHERE tenantid=? AND is_active_data=TRUE",
                    (self.tenant_id, self.tenant_id),
                )
            )
            records = [self._session_record(connection, identifier) for identifier in ids]
            records = [record for record in records if record is not None]
            records.sort(key=lambda record: (record["createdAt"], record["id"]), reverse=True)
            return {
                "conversations": [
                    self._metadata(record) for record in records[offset : offset + limit]
                ],
                "total": len(records),
                "limit": limit,
                "offset": offset,
            }

    def get(self, conversation_id: str) -> dict | None:
        """Return real question/answer rows in chronological order without fabricating replies."""
        from werkzeug.exceptions import HTTPException

        from ai_services.retrieval.scope import MeetingScope
        from ai_services.storage.qa_exchanges import (
            assert_scope,
            decode_exchange,
            exchange_messages,
        )

        with self._connection() as connection:
            record = self._session_record(connection, conversation_id)
            if record is None:
                return None
            messages = []
            for row in connection.execute(
                "SELECT * FROM conversation WHERE tenantid=? AND sessionid=? AND is_active_data=TRUE ORDER BY created_date,id",
                (self.tenant_id, conversation_id),
            ):
                value = decode_exchange(row)
                if value is not None:
                    try:
                        assert_scope(
                            connection,
                            self,
                            MeetingScope(conversation_id, tuple(value["meetingIds"])),
                        )
                    except HTTPException:
                        value = {
                            **value,
                            "state": "failed",
                            "error": {
                                "message": "A meeting used by this question is no longer available for answers."
                            },
                        }
                    messages.extend(exchange_messages(row, value))
                    continue
                if row["input"] is not None:
                    messages.append(
                        {
                            "id": row["id"],
                            "conversationId": row["sessionid"],
                            "role": "user",
                            "content": row["input"],
                            "createdAt": row["created_date"],
                        }
                    )
                if row["output"] is not None:
                    messages.append(
                        {
                            "id": row["id"] + "-answer",
                            "conversationId": row["sessionid"],
                            "role": "assistant",
                            "content": row["output"],
                            "createdAt": row["updated_date"],
                        }
                    )
            return {**self._metadata(record), "messages": messages}

    def rename(self, conversation_id: str, title: str) -> dict | None:
        """Rename session metadata without inserting or modifying question/answer content."""
        with self._connection(write=True) as connection:
            record = self._session_record(connection, conversation_id)
            return self._metadata(self._touch(record, title=title)) if record else None

    def delete(self, conversation_id: str) -> bool:
        """Soft-delete scoped meetings and exchanges while retaining artifacts for audit and recovery."""
        with self._connection(write=True) as connection:
            record = self._session_record(connection, conversation_id)
            if record is None:
                return False
            timestamp = utc_timestamp()
            for table in ("meeting", "conversation"):
                connection.execute(
                    f"UPDATE {table} SET is_active_data=FALSE, updated_by=?, updated_date=? WHERE tenantid=? AND sessionid=?",
                    (self.actor_id, timestamp, self.tenant_id, conversation_id),
                )
            self._touch(record, isActive=False)
            return True

    def add_message(self, conversation_id: str, content: str) -> dict | None:
        """Insert one real question with an empty answer and update audit metadata."""
        with self._connection(write=True) as connection:
            record = self._session_record(connection, conversation_id)
            if record is None:
                return None
            identifier, timestamp = str(uuid4()), utc_timestamp()
            connection.execute(
                "INSERT INTO conversation(id, sessionid, tenantid, input, output, conversation_type, "
                "created_by, updated_by, created_date, updated_date, is_active_data) VALUES(?,?,?,?,NULL,?,?,?,?,?,TRUE)",
                (
                    identifier,
                    conversation_id,
                    self.tenant_id,
                    content,
                    "user",
                    self.actor_id,
                    self.actor_id,
                    timestamp,
                    timestamp,
                ),
            )
            self._touch(record)
            return {
                "id": identifier,
                "conversationId": conversation_id,
                "role": "user",
                "content": content,
                "createdAt": timestamp,
            }
