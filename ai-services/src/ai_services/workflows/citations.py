"""Resolve model-supplied citations to the retrieved turn whose passage contains their quote."""

import copy
import logging
import re

from ai_services.workflows.qa_contracts import DraftAnswer

logger = logging.getLogger(__name__)
_LABEL = re.compile(r"(?m)^(L\d+ \[[^\]\n]+\] [^\n]+?: )")
_SPEAKER_MARKER = re.compile(r"\{\{speaker:([^{}]+)\}\}")
_REFERENCE = r"C\d+(?:\.T\d+)?"
_PARENTHETICAL_REFERENCES = re.compile(
    rf"\s*\(\s*(?:(?:chunk|turn)\s+)?{_REFERENCE}(?:\s*[,;]\s*(?:(?:chunk|turn)\s+)?{_REFERENCE})*\s*\)"
)
_PREFIXED_REFERENCE = re.compile(rf"\b(?:chunk|turn)\s+({_REFERENCE})\b")


class CitationRefs:
    """Show the model short references instead of 64-hex chunk IDs and long turn IDs.

    Models routinely mis-copy long identifiers, especially across several meetings, which made
    most multi-meeting answers fail citation checks. Tool results are presented with references
    such as ``C3`` (a chunk) and ``C3.T2`` (a turn in it). Everything the model sends back is
    translated to the real IDs here, so storage, validation and the UI only ever see real IDs.
    Unknown values pass through unchanged and are rejected by the normal checks.
    """

    def __init__(self) -> None:
        """Start with no references; they are allocated as evidence is first shown."""
        self._chunk_ref: dict[str, str] = {}
        self.chunks: dict[str, str] = {}
        self.turns: dict[str, str] = {}

    def present(self, result: dict) -> dict:
        """Return a copy of a tool result whose chunk and turn IDs are replaced by references."""
        shown = copy.deepcopy(result)
        for chunk in shown.get("chunks", []):
            real = chunk["chunk_id"]
            ref = self._chunk_ref.setdefault(real, f"C{len(self._chunk_ref) + 1}")
            self.chunks[ref] = real
            chunk["chunk_id"] = ref
            for number, coordinate in enumerate(chunk["citations"], start=1):
                turn_ref = f"{ref}.T{number}"
                self.turns[turn_ref] = coordinate["turn_id"]
                coordinate["turn_id"] = turn_ref
        return shown

    def resolve_chunk(self, value):
        """Translate a chunk reference to its real ID, leaving anything else untouched."""
        return self.chunks.get(value, value) if isinstance(value, str) else value

    def scrub(self, text):
        """Remove internal references the model wrote into claim text.

        Only references this instance actually issued are touched, and only when they are in
        parentheses or explicitly prefixed with ``chunk``/``turn``, so ordinary text such as a
        product named "C2" is left alone.
        """
        if not isinstance(text, str):
            return text

        def known(token: str) -> bool:
            """Whether the model was ever shown this reference."""
            return token in self.chunks or token in self.turns

        def drop_parenthetical(match: re.Match) -> str:
            """Delete a parenthetical made up only of issued references."""
            tokens = re.findall(_REFERENCE, match[0])
            return "" if tokens and all(known(token) for token in tokens) else match[0]

        text = _PARENTHETICAL_REFERENCES.sub(drop_parenthetical, text)
        text = _PREFIXED_REFERENCE.sub(
            lambda match: "that passage" if known(match[1]) else match[0], text
        )
        return re.sub(r"\s+([,.;:!?])", r"\1", text)

    def resolve_text(self, text):
        """Translate turn references inside ``{{speaker:TURN}}`` markers to real turn IDs.

        The prompt asks the model to name a speaker with a cited turn ID, and the only turn IDs
        it has seen are references, so markers in claim text must be translated like citations.
        """
        if not isinstance(text, str):
            return text
        return _SPEAKER_MARKER.sub(
            lambda match: "{{speaker:" + self.turns.get(match[1], match[1]) + "}}", text
        )

    def resolve_answer(self, arguments):
        """Return submit_answer arguments with references replaced by real IDs.

        Citation IDs and speaker markers in claim text are both translated. The input is never
        mutated, and malformed shapes are returned as given so schema validation reports them
        exactly as before.
        """
        if not isinstance(arguments, dict) or not isinstance(arguments.get("claims"), list):
            return arguments
        claims = []
        for claim in arguments["claims"]:
            if isinstance(claim, dict) and isinstance(claim.get("citations"), list):
                citations = [
                    {
                        **citation,
                        **(
                            {"chunk_id": self.resolve_chunk(citation["chunk_id"])}
                            if "chunk_id" in citation
                            else {}
                        ),
                        **(
                            {"turn_id": self.turns.get(citation["turn_id"], citation["turn_id"])}
                            if isinstance(citation.get("turn_id"), str)
                            else {}
                        ),
                    }
                    if isinstance(citation, dict)
                    else citation
                    for citation in claim["citations"]
                ]
                claim = {**claim, "citations": citations}
            if isinstance(claim, dict) and "text" in claim:
                claim = {**claim, "text": self.scrub(self.resolve_text(claim["text"]))}
            claims.append(claim)
        return {**arguments, "claims": claims}


def passage_for_turn(chunk: dict, turn_id: str) -> str | None:
    """Return one cited turn's protected text from a retrieved chunk, or None if it is absent.

    Chunk text is a sequence of ``L<line> [<timestamp>] <speaker>: <text>`` records, so a
    turn's passage is located by rebuilding its exact label from the chunk's coordinates.
    """
    coordinate = next((item for item in chunk["citations"] if item["turn_id"] == turn_id), None)
    if coordinate is None:
        return None
    label = f"L{coordinate['line_start']:03d} [{coordinate['timestamp']}] {coordinate['speaker']}: "
    parts = _LABEL.split(chunk["text"])
    passages = [parts[index + 1] for index in range(1, len(parts) - 1, 2) if parts[index] == label]
    return "\n".join(passages) if passages else None


def repair_citations(answer: DraftAnswer, issued: dict[str, dict]) -> DraftAnswer:
    """Point mis-addressed citations at the single retrieved turn that contains their quote.

    With several meetings the model often confuses meeting, chunk and turn identifiers while
    still quoting correctly. Because the quote is later verified verbatim against the cited
    passage, relocating a citation to the one retrieved turn that contains its quote cannot
    weaken that check. A citation is changed only when its current address is wrong and the
    quote matches exactly one candidate (preferring the cited chunk). Ambiguous, unmatched or
    quote-less citations are left untouched so the normal checks still reject them.
    """
    passages = {
        (chunk_id, item["turn_id"]): passage_for_turn(chunk, item["turn_id"])
        for chunk_id, chunk in issued.items()
        for item in chunk["citations"]
    }
    changed_chunk = changed_turn = 0
    claims = []
    for claim in answer.claims:
        citations = []
        for citation in claim.citations:
            quote = citation.quote
            current = passages.get((citation.chunk_id, citation.turn_id))
            if not quote or not quote.strip() or (current is not None and quote in current):
                citations.append(citation)
                continue
            matches = [key for key, text in passages.items() if text and quote in text]
            same_chunk = [key for key in matches if key[0] == citation.chunk_id]
            candidates = same_chunk or matches
            if len(candidates) != 1:
                citations.append(citation)
                continue
            chunk_id, turn_id = candidates[0]
            changed_chunk += chunk_id != citation.chunk_id
            changed_turn += turn_id != citation.turn_id
            citations.append(citation.model_copy(update={"chunk_id": chunk_id, "turn_id": turn_id}))
        claims.append(claim.model_copy(update={"citations": citations}))
    if not (changed_chunk or changed_turn):
        return answer
    logger.info(
        "qa.citations_repaired chunk_ids_fixed=%s turn_ids_fixed=%s", changed_chunk, changed_turn
    )
    return answer.model_copy(update={"claims": claims})
