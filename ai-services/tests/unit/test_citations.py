"""Verify short citation references round-trip and quote-based repair never invents evidence."""

import copy
import logging

from ai_services.workflows.citations import CitationRefs, passage_for_turn, repair_citations
from ai_services.workflows.qa_contracts import DraftAnswer, DraftCitation

CHUNK_A = "a" * 64
CHUNK_B = "b" * 64


def chunk(chunk_id, meeting, lines):
    """Build a retrieved chunk dict in the same shape the search tool returns."""
    text = "\n".join(f"L{number:03d} [00:0{number}] Speaker 1: {line}" for number, line in lines)
    return {
        "chunk_id": chunk_id,
        "meeting_id": meeting,
        "text": text,
        "citations": [
            {
                "turn_id": f"{meeting}-r1-line-{number}",
                "line_start": number,
                "line_end": number,
                "timestamp": f"00:0{number}",
                "speaker": "Speaker 1",
            }
            for number, _ in lines
        ],
    }


def issued_chunks():
    """Two chunks in different meetings with one unique and one repeated sentence."""
    first = chunk(CHUNK_A, "m1", [(1, "Friday was proposed."), (2, "Okay, fine.")])
    second = chunk(CHUNK_B, "m2", [(1, "Monday was confirmed."), (2, "Okay, fine.")])
    return {CHUNK_A: first, CHUNK_B: second}


def answer_citing(chunk_id, turn_id, quote, kind="evidence"):
    """Build a one-claim draft answer with a single citation."""
    citation = {"chunk_id": chunk_id, "turn_id": turn_id}
    if quote is not None:
        citation["quote"] = quote
    return DraftAnswer.model_validate(
        {
            "status": "answered",
            "claims": [
                {
                    "text": "A claim.",
                    "kind": kind,
                    "citations": [citation] if kind == "evidence" else [],
                }
            ],
        }
    )


def test_references_replace_real_ids_consistently_without_mutating_the_result():
    """Show short, stable references; the original tool result keeps its real IDs."""
    refs = CitationRefs()
    result = {"chunks": [issued_chunks()[CHUNK_A]]}
    original = copy.deepcopy(result)
    shown = refs.present(result)
    assert result == original
    assert shown["chunks"][0]["chunk_id"] == "C1"
    assert [item["turn_id"] for item in shown["chunks"][0]["citations"]] == ["C1.T1", "C1.T2"]
    again = refs.present({"chunks": [issued_chunks()[CHUNK_A], issued_chunks()[CHUNK_B]]})
    assert [c["chunk_id"] for c in again["chunks"]] == ["C1", "C2"]  # stable, then next number
    assert CHUNK_A not in str(shown) and "m1-r1-line" not in str(shown)


def test_answer_references_resolve_to_real_ids_and_unknown_values_pass_through():
    """Translate only references the model was actually shown; never mutate the input."""
    refs = CitationRefs()
    refs.present({"chunks": [issued_chunks()[CHUNK_A]]})
    arguments = {
        "status": "answered",
        "claims": [
            {
                "text": "t",
                "kind": "evidence",
                "citations": [
                    {"chunk_id": "C1", "turn_id": "C1.T2", "quote": "q"},
                    {"chunk_id": "C9", "turn_id": "not-a-ref", "quote": "q"},
                    {"turn_id": "C1.T1"},
                    "not-a-dict",
                ],
            },
            "not-a-claim",
        ],
    }
    before = copy.deepcopy(arguments)
    resolved = refs.resolve_answer(arguments)
    assert arguments == before
    citations = resolved["claims"][0]["citations"]
    assert citations[0] == {"chunk_id": CHUNK_A, "turn_id": "m1-r1-line-2", "quote": "q"}
    assert citations[1] == {"chunk_id": "C9", "turn_id": "not-a-ref", "quote": "q"}
    assert citations[2] == {"turn_id": "m1-r1-line-1"} and citations[3] == "not-a-dict"
    assert resolved["claims"][1] == "not-a-claim"
    for malformed in (None, "x", {"claims": "x"}, {"status": "answered"}):
        assert refs.resolve_answer(malformed) == malformed
    assert refs.resolve_chunk("C1") == CHUNK_A and refs.resolve_chunk(5) == 5


def test_passage_for_turn_returns_only_that_turns_text():
    """Locate one turn inside a multi-turn chunk and report missing turns as None."""
    data = issued_chunks()[CHUNK_A]
    assert passage_for_turn(data, "m1-r1-line-1").strip() == "Friday was proposed."
    assert passage_for_turn(data, "nope") is None


def test_valid_citations_are_left_untouched(caplog):
    """Do nothing, and log nothing, when the address and quote already agree."""
    answer = answer_citing(CHUNK_A, "m1-r1-line-1", "Friday was proposed.")
    with caplog.at_level(logging.INFO, logger="ai_services"):
        assert repair_citations(answer, issued_chunks()) is answer
    assert "qa.citations_repaired" not in caplog.text


def test_wrong_turn_or_chunk_is_repaired_to_the_single_turn_containing_the_quote(caplog):
    """Fix mis-addressed citations only when the quote identifies exactly one turn."""
    with caplog.at_level(logging.INFO, logger="ai_services"):
        wrong_turn = repair_citations(
            answer_citing(CHUNK_A, "m1-r1-line-2", "Friday was proposed."), issued_chunks()
        )
        meeting_id_as_chunk = repair_citations(
            answer_citing(
                "0b27cabf-1daa-40b9-91d8-a5b1303dfb0e", "garbage", "Monday was confirmed."
            ),
            issued_chunks(),
        )
    first = wrong_turn.claims[0].citations[0]
    second = meeting_id_as_chunk.claims[0].citations[0]
    assert (first.chunk_id, first.turn_id) == (CHUNK_A, "m1-r1-line-1")
    assert (second.chunk_id, second.turn_id) == (CHUNK_B, "m2-r1-line-1")
    assert "qa.citations_repaired chunk_ids_fixed=0 turn_ids_fixed=1" in caplog.text
    assert "chunk_ids_fixed=1 turn_ids_fixed=1" in caplog.text


def test_ambiguous_missing_or_absent_quotes_are_never_repaired():
    """Refuse to guess: leave the citation so the normal checks reject it."""
    issued = issued_chunks()
    repeated = answer_citing("unknown", "unknown", "Okay, fine.")  # appears in both meetings
    absent = answer_citing("unknown", "unknown", "A sentence nobody said.")
    no_quote = answer_citing("unknown", "unknown", None)
    blank = answer_citing("unknown", "unknown", "   ")
    for draft in (repeated, absent, no_quote, blank):
        repaired = repair_citations(draft, issued)
        assert repaired.claims[0].citations[0].chunk_id == "unknown"


def test_repeated_quote_prefers_the_cited_chunk_when_that_chunk_is_real():
    """Use the model's own chunk to break a tie between identical sentences in two meetings."""
    repaired = repair_citations(answer_citing(CHUNK_B, "wrong", "Okay, fine."), issued_chunks())
    citation = repaired.claims[0].citations[0]
    assert (citation.chunk_id, citation.turn_id) == (CHUNK_B, "m2-r1-line-2")


def test_limitation_claims_and_the_input_answer_are_untouched():
    """Never modify limitation claims, and return a copy rather than mutating the draft."""
    limitation = answer_citing("x", "y", None, kind="limitation")
    assert repair_citations(limitation, issued_chunks()) is limitation
    draft = answer_citing(CHUNK_A, "m1-r1-line-2", "Friday was proposed.")
    repair_citations(draft, issued_chunks())
    assert draft.claims[0].citations[0].turn_id == "m1-r1-line-2"


def test_citation_schema_accepts_non_hex_ids_so_downstream_checks_can_repair_or_reject():
    """A wrong-format ID no longer fails the whole answer at parse time."""
    citation = DraftCitation.model_validate({"chunk_id": "0b27cabf-1daa-40b9", "turn_id": "t"})
    assert citation.chunk_id == "0b27cabf-1daa-40b9"


def test_speaker_markers_in_claim_text_are_translated_like_citations():
    """Regression: {{speaker:C1.T2}} must become the real turn ID or name restoration fails."""
    refs = CitationRefs()
    refs.present({"chunks": [issued_chunks()[CHUNK_A]]})
    arguments = {
        "status": "answered",
        "claims": [
            {
                "text": "{{speaker:C1.T2}} agreed, then {{speaker:unknown-ref}} and {{speaker:C1.T1}}.",
                "kind": "evidence",
                "citations": [],
            },
            {"text": 5, "kind": "limitation", "citations": []},
        ],
    }
    resolved = refs.resolve_answer(arguments)
    assert resolved["claims"][0]["text"] == (
        "{{speaker:m1-r1-line-2}} agreed, then {{speaker:unknown-ref}} and {{speaker:m1-r1-line-1}}."
    )
    assert resolved["claims"][1]["text"] == 5  # non-string text is left for schema validation
    assert "{{speaker:C1.T2}}" in arguments["claims"][0]["text"]  # input not mutated


def shown_refs():
    """Return references for two chunks so scrubbing knows which tokens were really issued."""
    refs = CitationRefs()
    refs.present({"chunks": [issued_chunks()[CHUNK_A], issued_chunks()[CHUNK_B]]})
    return refs


def test_issued_references_in_parentheses_or_prefixed_are_removed_from_claim_text():
    """Regression: answers showed '(chunk C2)' because the model echoed the reference it saw."""
    refs = shown_refs()
    assert refs.scrub("In the second meeting (chunk C2), the team agreed.") == (
        "In the second meeting, the team agreed."
    )
    assert refs.scrub("Dev proposed it (C1.T1, C2) on Friday.") == "Dev proposed it on Friday."
    assert refs.scrub("See turn C1.T2 for details.") == "See that passage for details."
    assert refs.scrub("Plain text stays.") == "Plain text stays."
    assert refs.scrub(5) == 5


def test_scrub_never_touches_unissued_references_or_ordinary_uses_of_c_numbers():
    """Only references the model was actually shown are removed, and only in the safe forms."""
    refs = shown_refs()
    assert refs.scrub("The C2 project slipped.") == "The C2 project slipped."  # bare, not prefixed
    assert (
        refs.scrub("Launch (chunk C9) was moved.") == "Launch (chunk C9) was moved."
    )  # never issued
    assert refs.scrub("Ship model (C7 and C8) soon.") == "Ship model (C7 and C8) soon."


def test_answer_resolution_scrubs_references_and_still_translates_markers():
    """Claim text loses echoed references but keeps real speaker markers for local name restoration."""
    refs = shown_refs()
    resolved = refs.resolve_answer(
        {
            "status": "answered",
            "claims": [
                {
                    "text": "{{speaker:C1.T1}} proposed Friday (chunk C1).",
                    "kind": "evidence",
                    "citations": [],
                }
            ],
        }
    )
    assert resolved["claims"][0]["text"] == "{{speaker:m1-r1-line-1}} proposed Friday."
