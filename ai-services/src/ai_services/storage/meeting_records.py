"""Translate canonical meeting rows to the established upload API contract."""

import json
import sqlite3

from ai_services.storage.artifacts import ArtifactStore

LOCAL_TENANT_ID = "00000000-0000-0000-0000-000000000001"
LOCAL_ACTOR_ID = "local-user"


def meeting_values(
    item: dict, session_id: str, tenant_id: str, actor_id: str, source_key: str, timestamp: str
) -> dict:
    """Populate only supplied metadata and required audit/scope fields for a preview attachment."""
    return {
        "meeting_id": item["id"],
        "tenantid": tenant_id,
        "sessionid": session_id,
        "meeting_name": item["title"],
        "meeting_date_time": item.get("meetingDateTime"),
        "meeting_duration_seconds": item.get("meetingDurationSeconds"),
        "audience": json.dumps(item["audience"], ensure_ascii=False, allow_nan=False)
        if item.get("audience") is not None
        else None,
        "started_by": item.get("startedBy"),
        "stopped_by": item.get("stoppedBy"),
        "source_filename": item["filename"],
        "source_key": source_key,
        "upload_request_id": item.get("uploadRequestId", item["id"]),
        "ingestion_status": "pending",
        "created_by": actor_id,
        "updated_by": actor_id,
        "created_date": timestamp,
        "updated_date": timestamp,
        "is_active_data": 1,
    }


def insert_meeting(connection: sqlite3.Connection, values: dict) -> None:
    """Insert a parameterized meeting record with the canonical table's exact columns."""
    columns = list(values)
    connection.execute(
        f"INSERT INTO meeting ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
        [values[column] for column in columns],
    )


def meeting_payload(row: dict, artifacts: ArtifactStore, *, include_text: bool = True) -> dict:
    """Read new scoped metadata/previews while supporting previously migrated extraction artifacts."""
    payload = None
    if not include_text:
        payload = artifacts.read(artifacts.receipt_key(row["meeting_id"]))
    if payload is None:
        payload = artifacts.read(artifacts.meeting_key(row["meeting_id"]))
    if payload is None and row["source_key"] and row["source_key"].endswith(".json"):
        payload = artifacts.read(row["source_key"])
    if payload is None:
        raise sqlite3.DatabaseError("The meeting extraction artifact is missing.")
    if payload.get("originalSourceAvailable") and not artifacts.path(row["source_key"]).is_file():
        raise sqlite3.DatabaseError("The original meeting source file is missing.")
    return payload


def file_response(row: dict, artifacts: ArtifactStore, include_text: bool = True) -> dict:
    """Combine authoritative indexing status with immutable source metadata and extracted evidence."""
    payload = meeting_payload(row, artifacts, include_text=include_text)
    result = {
        "id": row["meeting_id"],
        "meetingId": row["meeting_id"],
        "conversationId": row["sessionid"],
        "sessionid": row["sessionid"],
        "filename": row["source_filename"],
        "sizeBytes": payload["sizeBytes"],
        "title": row["meeting_name"],
        "date": payload.get("date", ""),
        "revisionId": f"{row['meeting_id']}-r1",
        "createdAt": row["created_date"],
        "extractionStatus": "extracted",
        **ingestion_details(row, artifacts),
        "uploadRequestId": row["upload_request_id"],
        "originalSourceAvailable": payload.get("originalSourceAvailable", False),
    }
    if include_text:
        result.update(text=payload["text"], turns=payload["turns"])
    return result


def ingestion_details(row: dict, artifacts: ArtifactStore) -> dict:
    """Expose durable status and only failure details matching the same committed audit timestamp."""
    error = None
    if row["ingestion_status"] == "failed":
        try:
            detail = artifacts.read(artifacts.ingestion_key(row["meeting_id"]))
        except sqlite3.Error:
            detail = None
        if detail and detail.get("updatedAt") == row["updated_date"]:
            error = detail.get("error")
        if not isinstance(error, dict) or not isinstance(error.get("message"), str):
            error = {
                "code": "indexing_failed",
                "message": "Transcript indexing failed. Retry this transcript to index it again.",
            }
    return {
        "ingestionStatus": row["ingestion_status"],
        "ingestionUpdatedAt": row["updated_date"],
        "ingestionError": error,
        "searchStatus": "indexed" if row["ingestion_status"] == "ready" else "preview",
    }
