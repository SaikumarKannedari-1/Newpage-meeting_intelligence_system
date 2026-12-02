"""Keep ingestion claims and status durable in canonical meeting rows without changing the schema."""

from dataclasses import dataclass

from werkzeug.exceptions import Conflict, NotFound

from ai_services.ingestion.indexing import MeetingUnavailableError
from ai_services.storage.conversations import ConversationStore, utc_timestamp
from ai_services.storage.meeting_records import ingestion_details


@dataclass(frozen=True)
class IngestionJob:
    """Identify one immutable meeting attachment in its backend tenant and chat session."""

    tenantid: str
    sessionid: str
    meeting_id: str


class IngestionJobs:
    """Use short SQLite transactions and conditional status updates for the single-worker design."""

    def __init__(self, store: ConversationStore):
        """Share the application's pool and managed artifacts without opening another database."""
        self.store = store

    def recover(self) -> int:
        """Requeue active interrupted jobs only after the caller holds the exclusive worker lock."""
        with self.store._connection(write=True, operation="ingestion.recover") as connection:
            return connection.execute(
                "UPDATE meeting SET ingestion_status='pending',updated_by=?,updated_date=? "
                "WHERE tenantid=? AND is_active_data=TRUE AND ingestion_status='indexing'",
                ("ingestion-worker", utc_timestamp(), self.store.tenant_id),
            ).rowcount

    def claim(self) -> IngestionJob | None:
        """Atomically claim the oldest active pending record and release SQLite before processing."""
        with self.store._connection(write=True, operation="ingestion.claim") as connection:
            row = connection.execute(
                "SELECT meeting_id,sessionid FROM meeting WHERE tenantid=? AND is_active_data=TRUE "
                "AND ingestion_status='pending' ORDER BY created_date,meeting_id LIMIT 1",
                (self.store.tenant_id,),
            ).fetchone()
            if row is None:
                return None
            changed = connection.execute(
                "UPDATE meeting SET ingestion_status='indexing',updated_by=?,updated_date=? "
                "WHERE tenantid=? AND sessionid=? AND meeting_id=? AND is_active_data=TRUE "
                "AND ingestion_status='pending'",
                (
                    "ingestion-worker",
                    utc_timestamp(),
                    self.store.tenant_id,
                    row["sessionid"],
                    row["meeting_id"],
                ),
            ).rowcount
            return (
                IngestionJob(self.store.tenant_id, row["sessionid"], row["meeting_id"])
                if changed
                else None
            )

    def ensure_indexing(self, job: IngestionJob) -> None:
        """Reject a deleted or superseded job using scoped reads that finish before network calls."""
        with self.store._connection(operation="ingestion.check_active") as connection:
            row = connection.execute(
                "SELECT 1 FROM meeting WHERE tenantid=? AND sessionid=? AND meeting_id=? "
                "AND is_active_data=TRUE AND ingestion_status='indexing'",
                (self.store.tenant_id, job.sessionid, job.meeting_id),
            ).fetchone()
            if (
                job.tenantid != self.store.tenant_id
                or row is None
                or self.store._session_record(connection, job.sessionid) is None
            ):
                raise MeetingUnavailableError(
                    "Meeting is no longer active for this indexing attempt."
                )

    def finish(self, job: IngestionJob, *, error: dict | None = None) -> bool:
        """Commit ready/failed only for a still-active indexing job, publishing errors before failed SQL."""
        with self.store._connection(
            write=True, operation="ingestion.finish_failed" if error else "ingestion.finish_ready"
        ) as connection:
            row = connection.execute(
                "SELECT 1 FROM meeting WHERE tenantid=? AND sessionid=? AND meeting_id=? "
                "AND is_active_data=TRUE AND ingestion_status='indexing'",
                (self.store.tenant_id, job.sessionid, job.meeting_id),
            ).fetchone()
            if (
                job.tenantid != self.store.tenant_id
                or row is None
                or self.store._session_record(connection, job.sessionid) is None
            ):
                return False
            timestamp = utc_timestamp()
            if error is not None:
                self.store.artifacts.write(
                    self.store.artifacts.ingestion_key(job.meeting_id),
                    {"updatedAt": timestamp, "error": error},
                )
            return (
                connection.execute(
                    "UPDATE meeting SET ingestion_status=?,updated_by=?,updated_date=? WHERE tenantid=? "
                    "AND sessionid=? AND meeting_id=? AND is_active_data=TRUE AND ingestion_status='indexing'",
                    (
                        "failed" if error is not None else "ready",
                        "ingestion-worker",
                        timestamp,
                        self.store.tenant_id,
                        job.sessionid,
                        job.meeting_id,
                    ),
                ).rowcount
                == 1
            )

    def retry(self, session_id: str, meeting_id: str) -> None:
        """Explicitly requeue a failed attachment without replacing its source, request ID or chunk IDs."""
        with self.store._connection(write=True, operation="ingestion.retry") as connection:
            row = connection.execute(
                "SELECT ingestion_status,source_key FROM meeting WHERE tenantid=? AND sessionid=? "
                "AND meeting_id=? AND is_active_data=TRUE",
                (self.store.tenant_id, session_id, meeting_id),
            ).fetchone()
            if row is None or self.store._session_record(connection, session_id) is None:
                raise NotFound("Active transcript not found in this conversation.")
            if row["ingestion_status"] != "failed":
                raise Conflict(
                    "Only failed transcripts can be retried. Pending or indexing transcripts are already queued."
                )
            if (
                not row["source_key"]
                or not row["source_key"].startswith("sources/")
                or not self.store.artifacts.path(row["source_key"]).is_file()
            ):
                raise Conflict(
                    "The original source is unavailable. Restore it or upload the transcript again."
                )
            connection.execute(
                "UPDATE meeting SET ingestion_status='pending',updated_by=?,updated_date=? "
                "WHERE tenantid=? AND sessionid=? AND meeting_id=? AND ingestion_status='failed' AND is_active_data=TRUE",
                (
                    self.store.actor_id,
                    utc_timestamp(),
                    self.store.tenant_id,
                    session_id,
                    meeting_id,
                ),
            )

    def statuses(self, session_id: str) -> list[dict]:
        """Read small scoped status records even when an original or extraction artifact is unavailable."""
        with self.store._connection(operation="ingestion.read_status") as connection:
            if self.store._session_record(connection, session_id) is None:
                raise NotFound("Conversation not found.")
            rows = connection.execute(
                "SELECT meeting_id,ingestion_status,updated_date FROM meeting WHERE tenantid=? "
                "AND sessionid=? AND is_active_data=TRUE ORDER BY created_date,meeting_id",
                (self.store.tenant_id, session_id),
            ).fetchall()
            return [
                {
                    "id": row["meeting_id"],
                    "conversationId": session_id,
                    **ingestion_details(dict(row), self.store.artifacts),
                }
                for row in rows
            ]
