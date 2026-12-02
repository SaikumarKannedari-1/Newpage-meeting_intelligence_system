"""Stage original uploads before taking the SQLite write lock and publish immutable source artifacts."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from tempfile import TemporaryDirectory

from ai_services.observability.diagnostics import operation
from ai_services.storage.artifacts import ArtifactStore

logger = logging.getLogger(__name__)


@dataclass
class StagedUpload:
    """Hold local staging coordinates and a fingerprint without persisting raw bytes in SQLite."""

    item: dict
    source_key: str
    fingerprint: str
    publications: list[tuple[str, str]]

    def publish(self, artifacts: ArtifactStore, created_keys: list[str]) -> None:
        """Publish every file before its meeting insert while tracking rollback cleanup paths."""
        for temporary, final in self.publications:
            artifacts.publish(temporary, final)
            created_keys.append(final)


@contextmanager
def stage_uploads(artifacts: ArtifactStore, files: list[dict]) -> Iterator[list[StagedUpload]]:
    """Prepare complete raw files, previews, and small receipts and clean all temporary files on exit."""
    folder = artifacts.root / "staging"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(prefix="upload-", dir=folder) as temporary:
        relative = str(artifacts.path(temporary).relative_to(artifacts.root))
        staged = []
        for index, item in enumerate(files):
            source_key = artifacts.source_key(
                item["id"], item["filename"].rsplit(".", 1)[-1].lower()
            )
            content = item["sourceBytes"]
            payload = {key: value for key, value in item.items() if key != "sourceBytes"}
            fingerprint_data = {
                key: payload.get(key)
                for key in (
                    "filename",
                    "title",
                    "date",
                    "meetingDateTime",
                    "meetingDurationSeconds",
                    "audience",
                    "startedBy",
                    "stoppedBy",
                )
            }
            fingerprint_data["sourceSha256"] = sha256(content).hexdigest()
            fingerprint = sha256(
                json.dumps(
                    fingerprint_data, sort_keys=True, ensure_ascii=False, allow_nan=False
                ).encode()
            ).hexdigest()
            payload.update(
                artifactKind="original-upload",
                originalSourceAvailable=True,
                uploadFingerprint=fingerprint,
            )
            receipt = {key: value for key, value in payload.items() if key not in {"text", "turns"}}
            keys = [
                (f"{relative}/{index}.source", source_key),
                (f"{relative}/{index}.preview", artifacts.meeting_key(item["id"])),
                (f"{relative}/{index}.receipt", artifacts.receipt_key(item["id"])),
            ]
            with operation(
                logger, "upload.stage_source", meeting_id=item["id"], bytes=len(content)
            ):
                artifacts.write_bytes(keys[0][0], content)
                artifacts.write(keys[1][0], payload)
                artifacts.write(keys[2][0], receipt)
            staged.append(StagedUpload(item, source_key, fingerprint, keys))
        yield staged
