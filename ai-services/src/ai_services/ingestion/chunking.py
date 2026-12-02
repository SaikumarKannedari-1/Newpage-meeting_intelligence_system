"""Build deterministic evidence chunks within explicit sections using embedding-token limits."""

import re
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

import tiktoken

from ai_services.config.embeddings import EMBEDDING_MODEL
from ai_services.guardrails.privacy import TextMasker
from ai_services.ingestion.sections import assign_sections

CHUNKER_VERSION = "section-v1"
TARGET_TOKENS = 300
MAX_TOKENS = 450
MAX_CHUNK_BYTES = 16384
OVERLAP_TOKENS = 60
SENTENCE_END = re.compile(r"[.!?](?:[\"'’”)]*)\s+|[.!?](?:[\"'’”)]*)$")


@dataclass(frozen=True)
class Fragment:
    """Reference an exact span of a protected turn while retaining original citation coordinates."""

    turn_id: str
    line_start: int
    line_end: int
    timestamp: str
    original_timestamp: str
    speaker: str
    text: str
    text_start: int
    text_end: int
    turn_length: int
    overlap: bool = False

    def render(self) -> str:
        """Render the numbered speaker label identically for token counting and future search."""
        return f"L{self.line_start:03d} [{self.original_timestamp}] {self.speaker}: {self.text}"


@dataclass(frozen=True)
class PreparedChunk:
    """Contain only safe text and metadata ready for the later embedding/upsert step."""

    chunk_id: str
    tenantid: str
    sessionid: str
    meeting_id: str
    chunk_index: int
    chunk_text: str
    meta_data: dict


def token_count(text: str, encoding: tiktoken.Encoding) -> int:
    """Count literal transcript content, including strings resembling tokenizer special tokens."""
    return len(encoding.encode_ordinary(text))


def fits_chunk(text: str, encoding: tiktoken.Encoding) -> bool:
    """Respect both the embedding token budget and Milvus's UTF-8 VARCHAR byte capacity."""
    return (
        len(text.encode("utf-8")) <= MAX_CHUNK_BYTES and token_count(text, encoding) <= MAX_TOKENS
    )


def render_chunk(title: str, fragments: list[Fragment]) -> str:
    """Use a single rendering for size checks, dense embeddings and BM25 input."""
    return f"Section: {title}\n" + "\n".join(fragment.render() for fragment in fragments)


def split_turn(turn: dict, title: str, encoding: tiktoken.Encoding) -> list[Fragment]:
    """Prefer complete sentences, then split long sentences at Unicode-safe token-aware offsets."""
    text = turn["text"]
    base = Fragment(
        turn["id"],
        turn["lineNumber"],
        turn["endLineNumber"],
        turn["timestamp"],
        turn["originalTimestamp"],
        turn["speaker"],
        text,
        0,
        len(text),
        len(text),
    )
    if fits_chunk(render_chunk(title, [base]), encoding):
        return [base]
    label = render_chunk(title, [replace(base, text="")])
    if (
        token_count(label, encoding) >= MAX_TOKENS - 8
        or len(label.encode("utf-8")) >= MAX_CHUNK_BYTES - 32
    ):
        raise ValueError(
            f"Source line {base.line_start}: section/speaker label is too long to fit an evidence chunk."
        )
    boundaries = [match.end() for match in SENTENCE_END.finditer(text)]
    if not boundaries or boundaries[-1] != len(text):
        boundaries.append(len(text))
    fragments = []
    start = 0
    boundary_index = 0
    while start < len(text):
        # A bounded character window avoids repeatedly tokenizing the entire remaining turn.
        low, high = start + 1, min(len(text), start + MAX_TOKENS * 128)
        fit = start
        while low <= high:
            middle = (low + high) // 2
            candidate = replace(base, text=text[start:middle])
            if fits_chunk(render_chunk(title, [candidate]), encoding):
                fit = middle
                low = middle + 1
            else:
                high = middle - 1
        if fit == start:
            raise ValueError(
                f"Source line {base.line_start}: unable to fit text with its citation label."
            )
        while boundary_index < len(boundaries) and boundaries[boundary_index] <= start:
            boundary_index += 1
        sentence_end = None
        while boundary_index < len(boundaries) and boundaries[boundary_index] <= fit:
            sentence_end = boundaries[boundary_index]
            boundary_index += 1
        end = sentence_end or fit
        fragment = replace(base, text=text[start:end], text_start=start, text_end=end)
        # BPE token counts are not strictly monotonic; always verify the chosen boundary too.
        while not fits_chunk(render_chunk(title, [fragment]), encoding) and end > start:
            end -= 1
            fragment = replace(base, text=text[start:end], text_start=start, text_end=end)
        if end == start:
            raise ValueError(
                f"Source line {base.line_start}: unable to split the transcript safely."
            )
        fragments.append(fragment)
        start = end
    return fragments


def overlap_fragment(previous: Fragment, encoding: tiktoken.Encoding) -> Fragment | None:
    """Carry a complete prior turn, or its final complete sentence, only within the overlap cap."""
    if previous.text_end != previous.turn_length:
        return None
    if previous.text_start == 0 and token_count(previous.render(), encoding) <= OVERLAP_TOKENS:
        return replace(previous, overlap=True)
    boundaries = [0] + [match.end() for match in SENTENCE_END.finditer(previous.text)]
    if len(boundaries) < 2 or previous.text[boundaries[-1] :].strip():
        return None
    start = boundaries[-2]
    if start == 0 and previous.text_start > 0:
        return None
    sentence = previous.text[start : boundaries[-1]]
    candidate = replace(
        previous, text=sentence, text_start=previous.text_start + start, overlap=True
    )
    return candidate if token_count(candidate.render(), encoding) <= OVERLAP_TOKENS else None


def prepare_chunks(
    turns: list[dict],
    *,
    meeting_id: str,
    tenantid: str,
    sessionid: str,
    source_filename: str,
    masker: TextMasker,
    encoding: tiktoken.Encoding,
) -> list[PreparedChunk]:
    """Create protected, scoped chunks carrying the approved embedding model without external calls."""
    sections = assign_sections(turns, meeting_id)
    aliases = {
        speaker: f"Speaker {index + 1}"
        for index, speaker in enumerate(dict.fromkeys(turn["speaker"] for turn in turns))
    }
    protected_filename = masker.mask(source_filename)
    chunks = []
    current = []
    active = None
    title = ""

    def emit() -> None:
        """Append a chunk with source spans and a versioned ID, requiring genuinely new text."""
        if not current or not any(not fragment.overlap for fragment in current):
            return
        index = len(chunks)
        rendered = render_chunk(title, current)
        chunks.append(
            PreparedChunk(
                sha256(f"{meeting_id}:{CHUNKER_VERSION}:{index}".encode()).hexdigest(),
                tenantid,
                sessionid,
                meeting_id,
                index,
                rendered,
                {
                    "source_filename": protected_filename,
                    "chunker_version": CHUNKER_VERSION,
                    "embedding_model": EMBEDDING_MODEL,
                    "section_id": active["sectionId"],
                    "section_title": title,
                    "section_boundary": active["sectionBoundary"],
                    "section_line": active["sectionLine"],
                    "line_start": min(fragment.line_start for fragment in current),
                    "line_end": max(fragment.line_end for fragment in current),
                    "token_count": token_count(rendered, encoding),
                    "pii_policy": "mask",
                    "fragments": [asdict(fragment) for fragment in current],
                },
            )
        )

    for source in sections:
        if active is None or source["sectionId"] != active["sectionId"]:
            emit()
            current = []
            active = source
            title = masker.mask(source["sectionTitle"])
        turn = {
            **source,
            "text": masker.mask(source["text"]),
            "speaker": aliases[source["speaker"]],
        }
        if not turn["text"]:
            raise ValueError(f"Source line {turn['lineNumber']}: masking returned empty text.")
        for fragment in split_turn(turn, title, encoding):
            candidate = current + [fragment]
            if current and (
                not fits_chunk(render_chunk(title, candidate), encoding)
                or token_count(render_chunk(title, current), encoding) >= TARGET_TOKENS
            ):
                emit()
                overlap = overlap_fragment(current[-1], encoding)
                current = [overlap] if overlap else []
                if not fits_chunk(render_chunk(title, current + [fragment]), encoding):
                    current = []
            current.append(fragment)
    emit()
    return chunks
