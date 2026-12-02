"""Extract TXT, Teams DOCX, and WebVTT transcripts into text and stable speaker turns."""

import json
import re
from datetime import date
from uuid import uuid4

from werkzeug.datastructures import FileStorage, MultiDict
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge
from werkzeug.utils import secure_filename

from ai_services.ingestion.formats import docx_text, docx_turns, vtt_turns

MAX_FILES = 10
MAX_TOTAL_BYTES = 15 * 1024 * 1024
TURN_PATTERN = re.compile(
    r"^(?:\[(\d{2,}:\d{2}(?::\d{2})?)\]|(\d{2,}:\d{2}(?::\d{2})?))"
    r"\s+([^:—\[\]]+?)\s*(?::|—)\s*(.+)$"
)


def parse_turns(text: str, file_id: str, filename: str) -> list[dict]:
    """Require one timestamped turn per nonempty line and report the affected source line."""
    turns = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        match = TURN_PATTERN.fullmatch(line.strip())
        if not match:
            raise BadRequest(
                f"{filename}, line {line_number}: use [09:12] Priya: Meeting text. "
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
            }
        )
    if not turns:
        raise BadRequest(f"{filename}: the transcript is empty. Add a timestamped speaker turn.")
    return turns


def extract_file(upload: FileStorage, metadata: dict) -> dict:
    """Extract a bounded supported transcript without saving user-controlled filesystem paths."""
    original = upload.filename or ""
    filename = secure_filename(original)
    extension = filename.rsplit(".", 1)[-1].lower()
    if extension not in {"txt", "docx", "vtt", "vdt"} or "\x00" in original:
        raise BadRequest(
            "Choose .txt, .docx, or .vtt transcript files (.vdt accepts WebVTT content)."
        )
    content = upload.stream.read(MAX_TOTAL_BYTES + 1)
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
    title = metadata.get("title", filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " "))
    meeting_date = metadata.get("date", date.today().isoformat())
    if not isinstance(title, str) or not 1 <= len(title.strip()) <= 160:
        raise BadRequest(f"{filename}: meeting title must contain 1–160 characters.")
    try:
        if (
            not isinstance(meeting_date, str)
            or date.fromisoformat(meeting_date).isoformat() != meeting_date
        ):
            raise ValueError
    except ValueError as error:
        raise BadRequest(f"{filename}: use a valid meeting date in YYYY-MM-DD format.") from error
    file_id = str(uuid4())
    return {
        "id": file_id,
        "filename": filename,
        "sizeBytes": len(content),
        "text": text,
        "title": title.strip(),
        "date": meeting_date,
        "turns": (
            docx_turns(text, file_id, filename)
            if extension == "docx"
            else vtt_turns(text, file_id, filename)
            if extension in {"vtt", "vdt"}
            else parse_turns(text, file_id, filename)
        ),
    }


def extract_uploads(files: MultiDict, form: MultiDict, allow_title: bool = False) -> list[dict]:
    """Validate and extract the entire multipart batch before permitting any database writes."""
    if set(files) - {"files"}:
        raise BadRequest("Upload files under the repeated multipart field 'files'.")
    allowed_fields = {"metadata", "title"} if allow_title else {"metadata"}
    if set(form) - allowed_fields or any(len(form.getlist(key)) != 1 for key in form):
        raise BadRequest("Unexpected or repeated multipart metadata fields.")
    uploads = files.getlist("files")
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
    if any(not isinstance(item, dict) or set(item) - {"title", "date"} for item in metadata):
        raise BadRequest("Each metadata object may contain only title and date.")
    extracted, total = [], 0
    for upload, fields in zip(uploads, metadata, strict=True):
        item = extract_file(upload, fields)
        total += item["sizeBytes"]
        if total > MAX_TOTAL_BYTES:
            raise RequestEntityTooLarge(
                "A conversation can contain at most 15 MB of uploaded text."
            )
        extracted.append(item)
    return extracted
