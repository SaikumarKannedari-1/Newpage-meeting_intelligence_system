"""Verify user-facing Q&A error wording is plain, helpful and kept in step with failure reasons."""

import re
from pathlib import Path

import pytest

from ai_services.api.qa_errors import (
    FRIENDLY_MESSAGES,
    RETRYABLE_REASONS,
    friendly_message,
    public_qa_error,
)
from ai_services.ingestion.embeddings import EmbeddingError
from ai_services.workflows.answer_validation import AnswerValidationError
from ai_services.workflows.qa_agent import QAAgentError

SOURCE = Path(__file__).resolve().parents[2] / "src" / "ai_services"
# Reasons whose detailed message is deliberately shown because the operator must act on it.
OPERATOR_FACING = {"provider_error", "incompatible_source_references"}
JARGON = (
    "tool",
    "schema",
    "structured",
    "backend",
    "agent",
    "chunk",
    "turn_id",
    "api key",
    "token",
)


def emitted_reasons() -> set[str]:
    """Collect every reason code the guards can attach to an error, straight from the source."""
    found: set[str] = set()
    for relative in (
        "workflows/qa_agent.py",
        "workflows/answer_validation.py",
        "retrieval/evidence.py",
    ):
        text = (SOURCE / relative).read_text(encoding="utf-8")
        found |= set(re.findall(r'"qa\.answer_rejected",\s*"([a-z_]+)"', text))
        found |= set(re.findall(r'invalid_evidence\(\s*"([a-z_]+)"', text))
        found |= set(re.findall(r'\.reason = "([a-z_]+)"', text))
    return found


def test_every_failure_reason_has_friendly_wording_or_is_deliberately_operator_facing():
    """A new reason cannot ship with only an internal message unless someone decides it should."""
    reasons = emitted_reasons()
    assert len(reasons) >= 25  # guards against the regex silently matching nothing
    assert reasons - set(FRIENDLY_MESSAGES) - OPERATOR_FACING == set()
    assert not set(FRIENDLY_MESSAGES) - reasons, (
        "friendly wording exists for a reason nothing emits"
    )


@pytest.mark.parametrize("message", sorted(set(FRIENDLY_MESSAGES.values())))
def test_friendly_messages_are_plain_short_and_tell_the_person_what_to_do(message):
    """Keep wording free of internal terms and always offer a next step."""
    assert message.endswith(".") and len(message) <= 180
    lowered = message.lower()
    assert not any(word in lowered for word in JARGON), message
    assert re.search(r"\b(try|ask|select)\b", lowered), "must say what to do next"


def test_tagged_failures_get_friendly_text_and_untagged_or_operator_ones_keep_their_own():
    """Map by reason without hiding configuration problems the operator needs to read."""
    tagged = AnswerValidationError("internal: quote mismatch details")
    tagged.reason = "quote_not_verbatim"
    public, status = public_qa_error(tagged)
    assert (public["code"], status) == ("answer_not_verified", 502)
    assert public["message"] == FRIENDLY_MESSAGES["quote_not_verbatim"]
    assert "internal" not in public["message"]
    untagged = QAAgentError("Ask a question of 1\u20132000 characters.")
    assert public_qa_error(untagged)[0]["message"] == "Ask a question of 1\u20132000 characters."
    operator = QAAgentError(
        "The chat service rejected the backend API key. Correct OPENAI_API_KEY."
    )
    operator.reason = "provider_error"
    assert "OPENAI_API_KEY" in public_qa_error(operator)[0]["message"]
    embedding = EmbeddingError("OpenAI authentication failed (401). Correct OPENAI_API_KEY.")
    embedding.reason = "embedding_provider_invalid_api_key"
    assert "OPENAI_API_KEY" in friendly_message(embedding)


def test_only_model_output_failures_are_retryable():
    """Retry what a second sample can fix; fail fast on budget, provider, search and config errors."""
    assert {
        "quote_not_verbatim",
        "review_claim_unsupported",
        "review_schema_violation",
        "invalid_structured_output",
        "citation_not_in_retrieved_evidence",
        "absence_claim_from_partial_search",
    } <= RETRYABLE_REASONS
    assert not RETRYABLE_REASONS & {
        "unexpected_error",
        "context_budget_exceeded",
        "tool_call_limit",
        "model_call_limit",
        "provider_error",
        "milvus_search_failed",
        "cited_meeting_unavailable",
        "incompatible_source_references",
    }
