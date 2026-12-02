"""Authorize immutable meeting selections against SQLite before and after remote reads."""

from dataclasses import dataclass
from uuid import UUID

from ai_services.storage.conversations import ConversationStore


class EvidenceUnavailable(ValueError):
    """Report unavailable or unindexed evidence without disclosing other workspaces."""


@dataclass(frozen=True)
class MeetingScope:
    """Bind tools to backend-owned scope; model arguments cannot change tenant or selection."""

    session_id: str
    meeting_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        """Require canonical IDs and a bounded, nonempty selection without duplicates."""
        identifiers = (self.session_id, *self.meeting_ids)
        try:
            valid = all(
                isinstance(value, str) and str(UUID(value)) == value for value in identifiers
            )
        except ValueError:
            valid = False
        if (
            not valid
            or not 1 <= len(self.meeting_ids) <= 10
            or len(set(self.meeting_ids)) != len(self.meeting_ids)
        ):
            raise EvidenceUnavailable(
                "Select between 1 and 10 distinct available meetings in this conversation."
            )

    def require_ready(self, store: ConversationStore) -> None:
        """Hold only a short read; never keep SQLite transactions open during provider calls."""
        with store._connection(operation="retrieval_scope") as connection:
            if store._session_record(connection, self.session_id) is None:
                raise EvidenceUnavailable("The conversation or selected meeting is unavailable.")
            rows = connection.execute(
                "SELECT meeting_id, ingestion_status FROM meeting WHERE tenantid=? AND sessionid=? "
                "AND is_active_data=TRUE AND meeting_id IN ("
                + ",".join("?" for _ in self.meeting_ids)
                + ")",
                (store.tenant_id, self.session_id, *self.meeting_ids),
            ).fetchall()
        if {row["meeting_id"] for row in rows} != set(self.meeting_ids):
            raise EvidenceUnavailable("The conversation or selected meeting is unavailable.")
        if any(row["ingestion_status"] != "ready" for row in rows):
            raise EvidenceUnavailable(
                "Every selected transcript must finish indexing before it can be searched."
            )
