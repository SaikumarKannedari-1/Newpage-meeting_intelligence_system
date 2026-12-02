"""Verify the draft answer contract tolerates one known misplacement and nothing else."""

import logging

import pytest
from pydantic import ValidationError

from ai_services.workflows.qa_contracts import DraftAnswer

LIMITATION = {"text": "No owner was established.", "kind": "limitation", "citations": []}


def test_hoisted_missing_detail_is_moved_onto_limitation_claims(caplog):
    """Accept the model placing missing_detail beside status, and say so in the logs."""
    payload = {"status": "insufficient_evidence", "claims": [LIMITATION], "missing_detail": "owner"}
    with caplog.at_level(logging.INFO, logger="ai_services"):
        answer = DraftAnswer.model_validate(payload)
    assert answer.claims[0].missing_detail == "owner"
    assert "qa.draft_normalized fix=missing_detail_moved_to_claims" in caplog.text
    assert "missing_detail" in payload  # the caller's dict is never mutated


def test_claim_level_missing_detail_wins_over_a_hoisted_one():
    """Never overwrite a value the model placed correctly."""
    claim = {**LIMITATION, "missing_detail": "deadline"}
    answer = DraftAnswer.model_validate(
        {"status": "insufficient_evidence", "claims": [claim], "missing_detail": "owner"}
    )
    assert answer.claims[0].missing_detail == "deadline"


def test_hoisted_value_is_dropped_for_evidence_claims_and_still_validated():
    """Do not attach a limitation detail to evidence claims, and keep rejecting invalid values."""
    evidence = {
        "text": "Dev said so.",
        "kind": "evidence",
        "citations": [{"chunk_id": "0" * 64, "turn_id": "t", "quote": "q"}],
    }
    answer = DraftAnswer.model_validate(
        {"status": "answered", "claims": [evidence], "missing_detail": "owner"}
    )
    assert answer.claims[0].missing_detail == "other"
    with pytest.raises(ValidationError):
        DraftAnswer.model_validate(
            {"status": "insufficient_evidence", "claims": [LIMITATION], "missing_detail": "bogus"}
        )


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "insufficient_evidence", "claims": [LIMITATION], "explanation": "extra"},
        {"status": "insufficient_evidence", "claims": [{**LIMITATION, "reason": "extra"}]},
        {
            "status": "insufficient_evidence",
            "claims": [LIMITATION],
            "missing_detail": "owner",
            "x": 1,
        },
    ],
)
def test_every_other_unexpected_field_is_still_rejected(payload):
    """The tolerance is limited to one known field; the schema stays strict otherwise."""
    with pytest.raises(ValidationError, match="extra_forbidden"):
        DraftAnswer.model_validate(payload)


def test_non_dict_input_is_left_for_normal_validation():
    """Let pydantic report malformed payloads exactly as before."""
    with pytest.raises(ValidationError):
        DraftAnswer.model_validate("not a payload")
