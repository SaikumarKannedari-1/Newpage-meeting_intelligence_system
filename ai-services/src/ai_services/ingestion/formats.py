"""Extract Teams DOCX documents and WebVTT captions without external services."""

import re
from html.parser import HTMLParser
from io import BytesIO
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile
from zlib import error as DecompressionError

from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from ai_services.ingestion.sections import heading_title

MAX_EXTRACTED_BYTES = 15 * 1024 * 1024
WORD_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CUE_TIME = r"(?:\d{2,}:)?\d{2}:\d{2}\.\d{3}"
CUE_PATTERN = re.compile(rf"^({CUE_TIME})\s+-->\s+({CUE_TIME})(?:\s+.*)?$")
VOICE_PATTERN = re.compile(r"<v(?:\.[^\s>]+)*\s+([^>]+)>(.*?)(?:</v>|(?=<v[\s.])|$)", re.DOTALL)
DOCX_HEADER = re.compile(r"^(.+?)\s+(\d+:\d{2}(?::\d{2})?)$")
INLINE_TURN = re.compile(r"^\[?(\d+:\d{2}(?::\d{2})?)\]?\s+([^:—]+?)\s*[:—]\s*(.+)$")


class CaptionText(HTMLParser):
    """Read caption markup as text while decoding HTML entities exactly once."""

    def __init__(self):
        """Collect readable text without retaining formatting tags."""
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        """Retain words inside formatting and voice elements as plain text."""
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        """Preserve explicit caption line breaks."""
        if tag == "br":
            self.parts.append("\n")


def caption_text(value: str) -> str:
    """Strip caption formatting while preserving text for safe plain-text rendering."""
    parser = CaptionText()
    parser.feed(value)
    parser.close()
    return "".join(parser.parts).strip()


def timestamp(value: str, filename: str, location: str) -> str:
    """Validate elapsed time and normalize single-digit Teams minutes and zero hours."""
    parts = value.split(".")[0].split(":")
    if any(int(part) > 59 for part in parts[1:]):
        raise BadRequest(f"{filename}, {location}: invalid timestamp {value}.")
    if len(parts) == 3 and int(parts[0]) == 0:
        parts = parts[1:]
    return ":".join(part.zfill(2) for part in parts)


def vtt_turns(text: str, file_id: str, filename: str) -> list[dict]:
    """Parse WebVTT turns with original cue times, source lines, and distinct voice identities."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if not lines or not re.fullmatch(r"WEBVTT(?:[ \t].*)?", lines[0].strip()):
        raise BadRequest(
            f"{filename}, line 1: expected a WEBVTT header. Export as .vtt from Teams."
        )
    turns = []
    index = 1
    while index < len(lines) and lines[index].strip():
        index += 1  # WebVTT header metadata ends at its first blank line.
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        start = index
        while index < len(lines) and lines[index].strip():
            index += 1
        block = lines[start:index]
        if block[0].split(" ", 1)[0] in {"NOTE", "STYLE", "REGION"}:
            continue
        timing_index = 0 if "-->" in block[0] else 1
        match = (
            CUE_PATTERN.fullmatch(block[timing_index].strip())
            if timing_index < len(block)
            else None
        )
        line_number = start + timing_index + 1
        if not match:
            raise BadRequest(f"{filename}, line {line_number}: expected a WebVTT cue time range.")
        cue_start = timestamp(match[1], filename, f"line {line_number}")
        timestamp(match[2], filename, f"line {line_number}")
        if cue_seconds(match[2]) <= cue_seconds(match[1]):
            raise BadRequest(f"{filename}, line {line_number}: cue end must be after its start.")
        payload = "\n".join(block[timing_index + 1 :])
        voices = VOICE_PATTERN.findall(payload)
        if voices:
            captions = [(caption_text(speaker), caption_text(words)) for speaker, words in voices]
        else:
            plain = caption_text(payload)
            labelled = re.match(r"^([^:\n]+):\s*(.+)$", plain, re.DOTALL)
            captions = (
                [(labelled[1].strip(), labelled[2].strip())]
                if labelled
                else [("Unknown speaker", plain)]
            )
        for voice_index, (speaker, words) in enumerate(captions):
            if not speaker or not words:
                raise BadRequest(
                    f"{filename}, line {line_number}: the caption has no speaker or text."
                )
            turns.append(
                {
                    "id": f"{file_id}-r1-line-{line_number}-voice-{voice_index}",
                    "timestamp": cue_start,
                    "speaker": speaker,
                    "text": words,
                    "lineNumber": line_number,
                    "endLineNumber": start + len(block),
                    "originalTimestamp": match[1],
                }
            )
    if not turns:
        raise BadRequest(f"{filename}: no caption cues were found. Export a transcript from Teams.")
    return turns


def cue_seconds(value: str) -> float:
    """Compare WebVTT start and end times without discarding milliseconds."""
    total = 0.0
    for part in value.split(":"):
        total = total * 60 + float(part)
    return total


def docx_text(content: bytes, filename: str) -> str:
    """Read bounded Word document paragraphs without extracting paths or loading external links."""
    try:
        with ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            if len(entries) > 10000 or sum(entry.file_size for entry in entries) > 60 * 1024 * 1024:
                raise RequestEntityTooLarge(f"{filename}: the expanded Word document is too large.")
            document = archive.getinfo("word/document.xml")
            if document.file_size > MAX_EXTRACTED_BYTES:
                raise RequestEntityTooLarge(f"{filename}: extracted document text exceeds 15 MB.")
            with archive.open(document) as stream:
                xml = stream.read(MAX_EXTRACTED_BYTES + 1)
            if len(xml) > MAX_EXTRACTED_BYTES:
                raise RequestEntityTooLarge(f"{filename}: extracted document text exceeds 15 MB.")
        decoded = xml.decode("utf-8-sig")
        if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", decoded, re.IGNORECASE):
            raise BadRequest(f"{filename}: XML entity declarations are not supported.")
        root = ElementTree.fromstring(decoded)
    except (
        BadZipFile,
        KeyError,
        RuntimeError,
        NotImplementedError,
        UnicodeDecodeError,
        ElementTree.ParseError,
        DecompressionError,
        ValueError,
    ) as error:
        raise BadRequest(
            f"{filename}: this is not a readable DOCX document. Download the Teams transcript again."
        ) from error
    paragraphs = []
    for paragraph in root.iter(f"{WORD_NAMESPACE}p"):
        words = []
        for node in paragraph.iter():
            if node.tag == f"{WORD_NAMESPACE}t":
                words.append(node.text or "")
            elif node.tag in {f"{WORD_NAMESPACE}br", f"{WORD_NAMESPACE}cr"}:
                words.append("\n")
            elif node.tag == f"{WORD_NAMESPACE}tab":
                words.append("\t")
        paragraphs.append("".join(words))
    text = "\n".join(paragraphs)
    if not text.strip():
        raise BadRequest(f"{filename}: the document contains no transcript text.")
    return text


def docx_turns(text: str, file_id: str, filename: str) -> list[dict]:
    """Group Teams paragraphs with source spans and explicit Markdown section boundaries."""
    turns = []
    current = None
    spoken_parts = []
    section = None

    def finish_turn(location: str) -> None:
        """Join spoken paragraphs once so long turns do not cause quadratic string copying."""
        if current is None:
            return
        current["text"] = "\n".join(spoken_parts).strip()
        if not current["text"]:
            raise BadRequest(f"{filename}, {location}: the speaker has no spoken text.")

    lines = text.splitlines()
    index = 0
    while index < len(lines):
        source_line = index + 1
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        title = heading_title(line)
        if title:
            finish_turn(f"paragraph line {source_line}")
            current = None
            spoken_parts = []
            section = {"title": title, "line": source_line}
            continue
        inline = INLINE_TURN.fullmatch(line)
        header = DOCX_HEADER.fullmatch(line)
        if (
            not inline
            and not header
            and index < len(lines)
            and re.fullmatch(r"\d+:\d{2}(?::\d{2})?", lines[index].strip())
        ):
            header = DOCX_HEADER.fullmatch(f"{line} {lines[index].strip()}")
            index += 1
        if inline or header:
            finish_turn(f"paragraph line {index}")
            value = inline[1] if inline else header[2]
            current = {
                "id": f"{file_id}-r1-line-{index}",
                "timestamp": timestamp(value, filename, f"paragraph line {index}"),
                "speaker": inline[2].strip() if inline else header[1].strip(),
                "text": inline[3].strip() if inline else "",
                "lineNumber": source_line,
                "endLineNumber": index,
                "originalTimestamp": value,
                **({"section": section} if section else {}),
            }
            turns.append(current)
            spoken_parts = [current["text"]] if current["text"] else []
        elif re.search(r"\b(?:started|stopped) transcription\s*$", line, re.IGNORECASE):
            continue
        elif current:
            spoken_parts.append(line)
            current["endLineNumber"] = index
        # Teams adds meeting title/date before the first timed speaker paragraph.
    if not turns:
        raise BadRequest(
            f"{filename}: no timestamped speakers found. Use a Teams transcript export with speaker names and elapsed times."
        )
    finish_turn("final paragraph")
    return turns
