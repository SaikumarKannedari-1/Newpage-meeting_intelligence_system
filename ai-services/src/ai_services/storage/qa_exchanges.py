"""Persist idempotent scoped Q&A exchanges in the existing conversation input/output columns."""

import json
import time
from uuid import uuid4

from werkzeug.exceptions import Conflict, NotFound

from ai_services.observability.qa_tracing import stage
from ai_services.retrieval.scope import MeetingScope
from ai_services.storage.conversations import utc_timestamp


def decode_exchange(row) -> dict | None:
    """Read only versioned Q&A output envelopes; leave historical plain-text answers untouched."""
    if row["conversation_type"] != "meeting_qa" or not row["output"]:
        return None
    try:
        value = json.loads(row["output"])
        return value if isinstance(value, dict) and value.get("version") == 1 else None
    except (ValueError, TypeError):
        return None


def assert_scope(connection, store, scope: MeetingScope) -> None:
    """Check active/ready scope inside the same short write transaction as a status transition."""
    if store._session_record(connection, scope.session_id) is None:
        raise NotFound("Conversation not found.")
    rows = connection.execute(
        "SELECT meeting_id, ingestion_status FROM meeting WHERE tenantid=? AND sessionid=? AND is_active_data=TRUE AND meeting_id IN ("
        + ",".join("?" for _ in scope.meeting_ids)
        + ")",
        (store.tenant_id, scope.session_id, *scope.meeting_ids),
    ).fetchall()
    if {row["meeting_id"] for row in rows} != set(scope.meeting_ids):
        raise NotFound("A selected meeting is unavailable in this conversation.")
    if any(row["ingestion_status"] != "ready" for row in rows):
        raise Conflict("Every selected transcript must finish indexing before asking a question.")


class QAExchanges:
    """Use UUID exchange IDs and attempt leases to make HTTP retries safe without a new schema."""

    def __init__(self, store):
        """Retain the existing backend-owned tenant, actor and transaction configuration."""
        self.store = store

    def claim(
        self, scope: MeetingScope, identifier: str, question: str, lease_seconds: float
    ) -> dict:
        """Insert one real question, replay success, or exclusively claim a failed/stale attempt."""
        with self.store._connection(write=True, operation="qa_claim") as connection:
            assert_scope(connection, self.store, scope)
            row = connection.execute(
                "SELECT * FROM conversation WHERE id=?", (identifier,)
            ).fetchone()
            if row is not None:
                previous = decode_exchange(row)
                if (
                    row["tenantid"] != self.store.tenant_id
                    or row["sessionid"] != scope.session_id
                    or not row["is_active_data"]
                    or row["input"] != question
                    or previous is None
                    or set(previous["meetingIds"]) != set(scope.meeting_ids)
                ):
                    raise Conflict(
                        "This requestId was already used for a different question or selection. Start a new question."
                    )
                if previous["state"] == "ready":
                    return {**previous, "replayed": True}
                if previous["state"] == "running" and previous["leaseUntil"] > time.time():
                    raise Conflict(
                        "This question is still processing. Wait before retrying the same question."
                    )
            envelope = {
                "version": 1,
                "state": "running",
                "meetingIds": list(scope.meeting_ids),
                "attempt": str(uuid4()),
                "leaseUntil": time.time() + lease_seconds,
                "answer": None,
                "error": None,
            }
            timestamp = utc_timestamp()
            if row is None:
                connection.execute(
                    "INSERT INTO conversation (id,sessionid,tenantid,input,output,conversation_type,created_by,updated_by,created_date,updated_date,is_active_data) VALUES(?,?,?,?,?,'meeting_qa',?,?,?,?,TRUE)",
                    (
                        identifier,
                        scope.session_id,
                        self.store.tenant_id,
                        question,
                        json.dumps(envelope),
                        self.store.actor_id,
                        self.store.actor_id,
                        timestamp,
                        timestamp,
                    ),
                )
            else:
                connection.execute(
                    "UPDATE conversation SET output=?,updated_by=?,updated_date=? WHERE id=?",
                    (json.dumps(envelope), self.store.actor_id, timestamp, identifier),
                )
            self.store._touch(self.store._session_record(connection, scope.session_id))
            return {**envelope, "replayed": False}

    @stage("exchange.persist")
    def finish(
        self, scope: MeetingScope, identifier: str, attempt: str, *, answer=None, error=None
    ) -> None:
        """Commit only the owning active attempt and prevent a late worker from reviving deleted data."""
        with self.store._connection(write=True, operation="qa_finish") as connection:
            row = connection.execute(
                "SELECT * FROM conversation WHERE id=? AND tenantid=? AND sessionid=? AND is_active_data=TRUE",
                (identifier, self.store.tenant_id, scope.session_id),
            ).fetchone()
            current = decode_exchange(row) if row else None
            if current is None or current["attempt"] != attempt or current["state"] != "running":
                raise Conflict("This question attempt is no longer active.")
            if answer is not None:
                assert_scope(connection, self.store, scope)
            current.update(
                state="ready" if answer is not None else "failed",
                answer=answer,
                error=error,
                leaseUntil=0,
            )
            connection.execute(
                "UPDATE conversation SET output=?,updated_by=?,updated_date=? WHERE id=? AND tenantid=? AND sessionid=? AND is_active_data=TRUE",
                (
                    json.dumps(current, ensure_ascii=False, allow_nan=False),
                    self.store.actor_id,
                    utc_timestamp(),
                    identifier,
                    self.store.tenant_id,
                    scope.session_id,
                ),
            )
            record = self.store._session_record(connection, scope.session_id)
            if record is not None:
                self.store._touch(record)

    def history(self, scope: MeetingScope, exclude_id: str) -> list[dict]:
        """Use at most two completed exchanges with the exact same meeting selection as this question."""
        with self.store._connection(operation="qa_history") as connection:
            rows = connection.execute(
                "SELECT * FROM conversation WHERE tenantid=? AND sessionid=? AND id!=? AND conversation_type='meeting_qa' AND is_active_data=TRUE ORDER BY created_date DESC,id DESC LIMIT 30",
                (self.store.tenant_id, scope.session_id, exclude_id),
            ).fetchall()
        selected = []
        for row in rows:
            value = decode_exchange(row)
            if (
                value
                and value["state"] == "ready"
                and set(value["meetingIds"]) == set(scope.meeting_ids)
            ):
                selected.append((row, value))
                if len(selected) == 2:
                    break
        return [
            message
            for row, value in reversed(selected)
            for message in (
                {"role": "user", "text": row["input"][:1000]},
                {
                    "role": "assistant",
                    "text": " ".join(claim["text"] for claim in value["answer"]["claims"])[:1000],
                },
            )
        ]


def exchange_messages(row, value: dict) -> list[dict]:
    """Project operational envelopes as actual user/assistant messages, hiding leases and attempts."""
    base = {
        "conversationId": row["sessionid"],
        "meetingIds": value["meetingIds"],
        "requestId": row["id"],
    }
    messages = [
        {
            **base,
            "id": row["id"],
            "role": "user",
            "content": row["input"],
            "createdAt": row["created_date"],
        }
    ]
    if value["state"] == "ready":
        messages.append(
            {
                **base,
                "id": row["id"] + "-answer",
                "role": "assistant",
                "content": "\n".join(claim["text"] for claim in value["answer"]["claims"]),
                "answer": value["answer"],
                "createdAt": row["updated_date"],
            }
        )
    elif value["state"] == "failed":
        messages.append(
            {
                **base,
                "id": row["id"] + "-error",
                "role": "assistant",
                "content": value["error"]["message"],
                "failed": True,
                "createdAt": row["updated_date"],
            }
        )
    return messages
