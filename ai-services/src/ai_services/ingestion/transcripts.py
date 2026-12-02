"""Extract TXT, Teams DOCX, and WebVTT transcripts into text and stable speaker turns."""

import json
import logging
import re
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

from werkzeug.datastructures import FileStorage, MultiDict
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from ai_services.ingestion.formats import docx_text, docx_turns, vtt_turns
from ai_services.ingestion.sections import heading_title
from ai_services.observability.diagnostics import operation

logger = logging.getLogger(__name__)

MAX_FILES = 10
MAX_TOTAL_BYTES = 15 * 1024 * 1024
TURN_PATTERN = re.compile(
    r"^(?:\[(\d{2,}:\d{2}(?::\d{2})?)\]|(\d{2,}:\d{2}(?::\d{2})?))"
    r"\s+([^:—\[\]]+?)\s*(?::|—)\s*(.+)$"
)


def parse_turns(text: str, file_id: str, filename: str) -> list[dict]:
    """Parse timestamped turns and optional headings while preserving physical source positions."""
    turns = []
    section = None
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        title = heading_title(line)
        if title:
            section = {"title": title, "line": line_number}
            continue
        match = TURN_PATTERN.fullmatch(line.strip())
        if not match:
            raise BadRequest(
                f"{filename}, line {line_number}: use [09:12] <user name>: Meeting text. "
                "Each nonempty line needs a timestamp, speaker, and spoken text."
            )
        timestamp = match[1] or match[2]
        speaker, spoken_text = match[3].strip(), match[4].strip()
        if any(int(part) > 59 for part in timestamp.split(":")[1:]):
            raise BadRequest(
                f"{filename}, line {line_number}: use a valid MM:SS or HH:MM:SS timestamp."
            )
        if not speaker or not spoken_text:
            raise BadRequest(f"{filename}, line {line_number}: include a speaker and spoken text.")
        turns.append(
            {
                "id": f"{file_id}-r1-line-{line_number}",
                "timestamp": timestamp,
                "speaker": speaker,
                "text": spoken_text,
                "lineNumber": line_number,
                "endLineNumber": line_number,
                "originalTimestamp": timestamp,
                **({"section": section} if section else {}),
            }
        )
    if not turns:
        raise BadRequest(f"{filename}: the transcript is empty. Add a timestamped speaker turn.")
    return turns


def extract_file(
    upload: FileStorage,
    metadata: dict,
    *,
    preserve_source: bool = False,
    file_id: str | None = None,
) -> dict:
    """Extract a bounded transcript, reusing immutable meeting identity when preparing stored sources."""
    original = upload.filename or ""
    filename = secure_filename(original)
    extension = filename.rsplit(".", 1)[-1].lower()
    if extension not in {"txt", "docx", "vtt", "vdt"} or "\x00" in original:
        raise BadRequest(
            "Choose .txt, .docx, or .vtt transcript files (.vdt accepts WebVTT content)."
        )
    source_kind = "stored_source" if file_id else "upload"
    file_id = file_id or str(uuid4())
    content = upload.stream.read(MAX_TOTAL_BYTES + 1)
    logger.info(
        "transcript.file_received source=%s meeting_id=%s format=%s bytes=%s",
        source_kind,
        file_id,
        extension,
        len(content),
    )
    if len(content) > MAX_TOTAL_BYTES:
        raise RequestEntityTooLarge(
            f"{filename}: files must fit within the 15 MB conversation limit."
        )
    try:
        text = docx_text(content, filename) if extension == "docx" else content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise BadRequest(
            f"{filename}: save the file as UTF-8 plain text and upload it again."
        ) from error
    if any(ord(character) < 32 and character not in "\t\r\n" for character in text):
        raise BadRequest(
            f"{filename}: binary/control characters are not allowed. Use UTF-8 plain text."
        )
    title = metadata.get("title", filename.rsplit(".", 1)[0])
    meeting_date = metadata.get("date")
    if not isinstance(title, str) or not 1 <= len(title.strip()) <= 160:
        raise BadRequest(f"{filename}: meeting title must contain 1–160 characters.")
    try:
        if meeting_date is not None and (
            not isinstance(meeting_date, str)
            or date.fromisoformat(meeting_date).isoformat() != meeting_date
        ):
            raise ValueError
    except ValueError as error:
        raise BadRequest(f"{filename}: use a valid meeting date in YYYY-MM-DD format.") from error
    supplied = normalize_metadata(metadata, filename)
    with operation(logger, "transcript.parse", meeting_id=file_id, file_format=extension):
        turns = (
            docx_turns(text, file_id, filename)
            if extension == "docx"
            else vtt_turns(text, file_id, filename)
            if extension in {"vtt", "vdt"}
            else parse_turns(text, file_id, filename)
        )
    logger.info(
        "transcript.parsed meeting_id=%s turns=%s speakers=%s source_lines=%s",
        file_id,
        len(turns),
        len({turn["speaker"] for turn in turns}),
        len(text.splitlines()),
    )
    result = {
        "id": file_id,
        "filename": filename,
        "sizeBytes": len(content),
        "text": text,
        "title": title.strip(),
        "date": meeting_date or "",
        **supplied,
        "turns": turns,
    }
    if preserve_source:
        result["sourceBytes"] = content
    return result


def normalize_metadata(metadata: dict, filename: str) -> dict:
    """Validate supplied source metadata and stable request identity without inventing unknown details."""
    try:
        request_id = (
            str(UUID(metadata["uploadRequestId"]))
            if "uploadRequestId" in metadata
            else str(uuid4())
        )
    except (ValueError, TypeError, AttributeError) as error:
        raise BadRequest(f"{filename}: uploadRequestId must be a UUID reused on retry.") from error
    timestamp = metadata.get("meetingDateTime")
    if timestamp is not None:
        try:
            parsed = datetime.fromisoformat(timestamp)
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError
            timestamp = parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")
        except (ValueError, TypeError) as error:
            raise BadRequest(f"{filename}: meetingDateTime must include its timezone.") from error
    duration = metadata.get("meetingDurationSeconds")
    if duration is not None and (type(duration) is not int or duration < 0):
        raise BadRequest(f"{filename}: meetingDurationSeconds must be a nonnegative integer.")
    audience = metadata.get("audience")
    if audience is not None:
        try:
            if not isinstance(audience, list):
                raise TypeError
            json.dumps(audience, allow_nan=False)
        except (ValueError, TypeError) as error:
            raise BadRequest(f"{filename}: audience must be a valid JSON array.") from error
    for key in ("startedBy", "stoppedBy"):
        value = metadata.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise BadRequest(f"{filename}: {key} must be a nonempty string when supplied.")
    return {
        "uploadRequestId": request_id,
        "meetingDateTime": timestamp,
        "meetingDurationSeconds": duration,
        "audience": audience,
        "startedBy": metadata.get("startedBy"),
        "stoppedBy": metadata.get("stoppedBy"),
    }


def extract_uploads(
    files: MultiDict, form: MultiDict, allow_title: bool = False, *, preserve_source: bool = False
) -> list[dict]:
    """Validate and extract the entire multipart batch before permitting any database writes."""
    if set(files) - {"files"}:
        raise BadRequest("Upload files under the repeated multipart field 'files'.")
    allowed_fields = {"metadata", "title", "sessionid"} if allow_title else {"metadata"}
    if set(form) - allowed_fields or any(len(form.getlist(key)) != 1 for key in form):
        raise BadRequest("Unexpected or repeated multipart metadata fields.")
    uploads = files.getlist("files")
    logger.info("upload.batch_received files=%s", len(uploads))
    if not 1 <= len(uploads) <= MAX_FILES:
        raise BadRequest(
            "Upload between 1 and 10 transcript files per batch; each conversation allows 10 files."
        )
    try:
        metadata = json.loads(form["metadata"]) if "metadata" in form else [{} for _ in uploads]
    except (ValueError, TypeError) as error:
        raise BadRequest("metadata must be a JSON array containing one object per file.") from error
    if not isinstance(metadata, list) or len(metadata) != len(uploads):
        raise BadRequest("metadata must contain one object per file, in upload order.")
    allowed_metadata = {
        "title",
        "date",
        "uploadRequestId",
        "meetingDateTime",
        "meetingDurationSeconds",
        "audience",
        "startedBy",
        "stoppedBy",
    }
    if any(not isinstance(item, dict) or set(item) - allowed_metadata for item in metadata):
        raise BadRequest("Unexpected transcript metadata fields.")
    extracted, total = [], 0
    for index, (upload, fields) in enumerate(zip(uploads, metadata, strict=True), start=1):
        with operation(logger, "upload.extract", file_index=index):
            item = extract_file(upload, fields, preserve_source=preserve_source)
        total += item["sizeBytes"]
        if total > MAX_TOTAL_BYTES:
            raise RequestEntityTooLarge(
                "A conversation can contain at most 15 MB of uploaded text."
            )
        extracted.append(item)
    if len({item["uploadRequestId"] for item in extracted}) != len(extracted):
        raise BadRequest("Each selected file must have a distinct uploadRequestId.")
    return extracted
