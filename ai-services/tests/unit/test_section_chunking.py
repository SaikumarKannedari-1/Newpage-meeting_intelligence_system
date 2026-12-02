"""Check deterministic section-aware chunking, token budgets and complete source coverage offline."""

from collections import defaultdict
from dataclasses import asdict

import pytest
from werkzeug.exceptions import BadRequest

from ai_services.ingestion.chunking import MAX_TOKENS, OVERLAP_TOKENS, prepare_chunks, token_count
from ai_services.ingestion.sections import assign_sections
from ai_services.ingestion.tokenizer import load_tokenizer
from ai_services.ingestion.transcripts import parse_turns


class IdentityMasker:
    """Keep synthetic fixture text intact so tests can prove exact coverage before masking."""

    def mask(self, text):
        """Return synthetic content unchanged without pretending to provide production protection."""
        return text


@pytest.fixture
def encoding():
    """Use the real, locally installed embedding tokenizer without downloading assets."""
    return load_tokenizer()


def chunk(text, encoding, meeting="meeting-1", masker=None):
    """Prepare synthetic fixture turns through the real parser and section-aware chunker."""
    turns = parse_turns(text, meeting, "review.txt")
    return turns, prepare_chunks(
        turns,
        meeting_id=meeting,
        tenantid="tenant-1",
        sessionid="session-1",
        source_filename="review.txt",
        masker=masker or IdentityMasker(),
        encoding=encoding,
    )


def assert_coverage(turns, chunks, encoding):
    """Verify source coverage, rendered budgets, and the approved embedding-model metadata."""
    parts = defaultdict(list)
    for item in chunks:
        assert token_count(item.chunk_text, encoding) <= MAX_TOKENS
        assert len(item.chunk_text.encode("utf-8")) <= 16384
        assert item.meta_data["token_count"] == token_count(item.chunk_text, encoding)
        assert item.meta_data["embedding_model"] == "text-embedding-3-small"
        assert any(not piece["overlap"] for piece in item.meta_data["fragments"])
        for piece in item.meta_data["fragments"]:
            if not piece["overlap"]:
                parts[piece["turn_id"]].append(piece)
    for turn in turns:
        spans = parts[turn["id"]]
        assert "".join(span["text"] for span in spans) == turn["text"]
        position = 0
        for span in spans:
            assert span["text_start"] == position
            position = span["text_end"]
            assert span["line_start"] == turn["lineNumber"]
            assert span["original_timestamp"] == turn["originalTimestamp"]
        assert position == len(turn["text"])


def test_short_transcript_stays_one_chunk_and_duplicate_times_have_distinct_ids(encoding):
    """Pack a small unsectioned transcript once and preserve exact duplicate-time turn references."""
    turns, chunks = chunk("[00:01] Isha: Review the plan.\n[00:01] Dev: Agreed.", encoding)
    assert len(chunks) == 1
    assert turns[0]["id"] != turns[1]["id"]
    assert "L001 [00:01] Speaker 1:" in chunks[0].chunk_text
    assert_coverage(turns, chunks, encoding)


def test_explicit_sections_and_repeated_headings_never_merge(encoding):
    """Separate sections even when all turns together would fit under the token limit."""
    text = "\n## Launch readiness\n[01:00] Isha: We need QA.\n\n## Actions\n[01:01] Dev: I own retesting.\n## Actions\n[01:02] Dev: Send notes."
    turns, chunks = chunk(text, encoding)
    assert [turn["lineNumber"] for turn in turns] == [3, 6, 8]
    assert [item.meta_data["section_title"] for item in chunks] == [
        "Launch readiness",
        "Actions",
        "Actions",
    ]
    assert len({item.meta_data["section_id"] for item in chunks}) == 3
    assert all(not part["overlap"] for item in chunks for part in item.meta_data["fragments"])
    assert_coverage(turns, chunks, encoding)


def test_spoken_transitions_are_explicit_and_remain_source_text(encoding):
    """Avoid inventing topics from ordinary mentions while honoring anchored transition cues."""
    text = "[00:01] Isha: We discussed the next topic yesterday.\n[00:02] Dev: Next topic: Rollout. We need a checklist.\n[00:03] Isha: Good.\n[00:04] Dev: Moving on to: Actions. Send the revised plan."
    turns, chunks = chunk(text, encoding)
    assert [item.meta_data["section_title"] for item in chunks] == [
        "Transcript",
        "Rollout",
        "Actions",
    ]
    assert [item.meta_data["section_boundary"] for item in chunks] == [
        "default",
        "spoken_transition",
        "spoken_transition",
    ]
    assert_coverage(turns, chunks, encoding)


@pytest.mark.parametrize(
    "text",
    [
        "[00:01] Isha: " + "Review the deployment plan carefully. " * 550,
        "[01:02:03] Isha: " + "无句号的很长文本😀🧪" * 700,
        "\n".join(
            f"[00:01] Speaker {index % 3}: " + "Review the plan. " * 18 for index in range(90)
        ),
        "[00:01] Isha: " + "x" * 30000 + ". Final sentence.",
        "[00:01] Isha: Begin" + " " * 50000 + "end.",
    ],
)
def test_long_sources_keep_all_content_and_line_coordinates(text, encoding):
    """Respect token limits for oversized sentences, Unicode and long multi-turn meetings."""
    turns, chunks = chunk(text, encoding)
    assert len(chunks) > 1
    assert_coverage(turns, chunks, encoding)
    assert [item.chunk_index for item in chunks] == list(range(len(chunks)))
    for item in chunks:
        for part in item.meta_data["fragments"]:
            if part["overlap"]:
                label = f"L{part['line_start']:03d} [{part['original_timestamp']}] {part['speaker']}: {part['text']}"
                assert token_count(label, encoding) <= OVERLAP_TOKENS


def test_retries_are_deterministic_and_meetings_remain_scoped(encoding):
    """Reuse identical chunk IDs and metadata on replay but separate immutable meeting identities."""
    text = "## Actions\n[00:01] Dev: Send the revised plan."
    _, first = chunk(text, encoding)
    _, replay = chunk(text, encoding)
    _, other = chunk(text, encoding, meeting="meeting-2")
    assert [asdict(item) for item in first] == [asdict(item) for item in replay]
    assert first[0].chunk_id != other[0].chunk_id
    assert len(first[0].chunk_id) == 64


def test_overlap_uses_complete_turns_or_the_last_complete_sentence(encoding):
    """Carry real context within a section while ensuring final overlap never becomes its own chunk."""
    text = "\n".join(
        f"[00:01] Isha: Turn {index}. " + "Review the plan. " * 8 for index in range(30)
    )
    turns, chunks = chunk(text, encoding)
    overlaps = [part for item in chunks for part in item.meta_data["fragments"] if part["overlap"]]
    assert overlaps
    assert all(
        part["text_start"] == 0 and part["text_end"] == part["turn_length"] for part in overlaps
    )
    assert_coverage(turns, chunks, encoding)
    text = "[00:01] Isha: " + "Review the plan. " * 80 + "Final decision.\n[00:02] Dev: Agreed."
    turns, chunks = chunk(text, encoding)
    overlaps = [part for item in chunks for part in item.meta_data["fragments"] if part["overlap"]]
    assert any(part["text"].strip() == "Final decision." for part in overlaps)
    assert_coverage(turns, chunks, encoding)


def test_invalid_lines_after_headings_keep_physical_line_numbers():
    """Report the affected line and reject heading-only input instead of silently accepting it."""
    with pytest.raises(BadRequest, match="review.txt, line 4"):
        parse_turns("## Review\n\n[00:01] Dev: Ready.\nbroken", "m", "review.txt")
    with pytest.raises(BadRequest, match="empty"):
        parse_turns("## Review", "m", "review.txt")


def test_oversized_section_label_fails_actionably(encoding):
    """Reject labels that alone exceed the evidence budget without dropping the source turn."""
    with pytest.raises(ValueError, match="Source line 2"):
        chunk("## " + "topic " * 1000 + "\n[00:01] Dev: Ready.", encoding)


def test_section_assignment_preserves_source_dicts():
    """Annotate copies so original preview turns remain unchanged for evidence viewing."""
    turns = parse_turns("[00:01] Dev: Next topic: QA.", "m", "review.txt")
    assert assign_sections(turns, "m")[0]["sectionTitle"] == "QA"
    assert "sectionId" not in turns[0]
