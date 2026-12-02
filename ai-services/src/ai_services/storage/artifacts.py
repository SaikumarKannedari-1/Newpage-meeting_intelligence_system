"""Store session metadata and extracted previews outside the canonical two-table schema."""

import json
import os
import sqlite3
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4


class ArtifactStore:
    """Own private JSON files addressed exclusively by server-generated scope and record IDs."""

    def __init__(self, root: Path, tenant_id: str):
        """Resolve the storage root and validate the backend-controlled tenant identifier."""
        self.root = root.resolve()
        self.tenant_id = str(UUID(tenant_id))

    def session_key(self, session_id: str) -> str:
        """Construct a scoped session metadata key without accepting filesystem paths."""
        return f"sessions/{self.tenant_id}/{sha256(session_id.encode()).hexdigest()}.json"

    def meeting_key(self, meeting_id: str) -> str:
        """Construct a stable extracted-preview key for an immutable attachment."""
        return f"meetings/{self.tenant_id}/{sha256(meeting_id.encode()).hexdigest()}.json"

    def receipt_key(self, meeting_id: str) -> str:
        """Address small immutable upload metadata independently of the full extraction preview."""
        return f"receipts/{self.tenant_id}/{sha256(meeting_id.encode()).hexdigest()}.json"

    def ingestion_key(self, meeting_id: str) -> str:
        """Address sanitized job failure details independently of immutable source and preview files."""
        return f"ingestion/{self.tenant_id}/{sha256(meeting_id.encode()).hexdigest()}.json"

    def source_key(self, meeting_id: str, extension: str) -> str:
        """Create an original-file key using only server identity and a validated format suffix."""
        if extension not in {"txt", "docx", "vtt", "vdt"}:
            raise ValueError("Unsupported transcript source extension.")
        return f"sources/{self.tenant_id}/{sha256(meeting_id.encode()).hexdigest()}.{extension}"

    def path(self, key: str) -> Path:
        """Reject keys that escape the application-managed directory, including symlink escapes."""
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root):
            raise sqlite3.DatabaseError("Stored artifact key is outside application storage.")
        return path

    def read(self, key: str) -> dict | None:
        """Read a JSON object while translating filesystem failures to safe storage errors."""
        try:
            path = self.path(key)
            if not path.exists():
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise TypeError("Expected an object")
            return data
        except (OSError, ValueError, TypeError) as error:
            raise sqlite3.DatabaseError("Stored artifact could not be read.") from error

    def write(self, key: str, value: dict) -> None:
        """Atomically publish a private UTF-8 JSON file and remove staging files on failure."""
        self.write_bytes(
            key, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        )

    @staticmethod
    def _sync_directory(path: Path) -> None:
        """Persist published directory entries before a SQLite row can reference their files."""
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def write_bytes(self, key: str, value: bytes) -> None:
        """Flush a complete private file before atomically publishing its directory entry."""
        path = self.path(key)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with temporary.open("xb") as stream:
                os.chmod(temporary, 0o600)
                stream.write(value)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            self._sync_directory(path.parent)
        except (OSError, ValueError) as error:
            raise sqlite3.DatabaseError("Stored artifact could not be saved.") from error
        finally:
            temporary.unlink(missing_ok=True)

    def publish(self, staged_key: str, final_key: str) -> None:
        """Link a flushed staged file into immutable storage without overwriting an existing source."""
        target = self.path(final_key)
        linked = False
        try:
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.link(self.path(staged_key), target)
            linked = True
            self._sync_directory(target.parent)
        except OSError as error:
            if linked:
                target.unlink(missing_ok=True)
            raise sqlite3.DatabaseError(
                "The immutable upload file could not be published."
            ) from error

    def remove(self, key: str) -> None:
        """Remove an artifact that was created by a failed database transaction."""
        self.path(key).unlink(missing_ok=True)

    def sessions(self) -> list[dict]:
        """Enumerate metadata only for the current backend tenant."""
        folder = self.root / "sessions" / self.tenant_id
        records = []
        for path in folder.glob("*.json"):
            record = self.read(str(path.relative_to(self.root)))
            if record and record.get("isActive", True) and record.get("tenantid") == self.tenant_id:
                records.append(record)
        return records
