"""Map only trusted Q&A failures to actionable API errors without reflecting provider payloads."""

import sqlite3

from sqlalchemy.exc import SQLAlchemyError
from werkzeug.exceptions import HTTPException

from ai_services.config.qa import QAConfigurationError
from ai_services.guardrails.privacy import PrivacyError
from ai_services.ingestion.embeddings import EmbeddingError
from ai_services.retrieval.budget import QABudgetExceeded
from ai_services.retrieval.evidence import RetrievalError
from ai_services.retrieval.scope import EvidenceUnavailable
from ai_services.workflows.answer_validation import AnswerValidationError
from ai_services.workflows.qa_agent import QAAgentError

VERIFY_FAILED = (
    "I couldn't verify that answer against the transcript, so I haven't shown it. "
    "Please try again, or ask about one specific topic or person."
)
PREPARE_FAILED = "Something went wrong while putting that answer together. Please try again."
SEARCH_FAILED = "I couldn't search the meeting just now. Please try again in a moment."
STEPS_EXHAUSTED = (
    "I ran out of search steps before finding a clear answer. Try a more specific question."
)

# End-user wording keyed by the machine-readable `reason` set where each guard rejects output.
# Internal exception messages stay unchanged for logs and tests. Operator-facing configuration
# problems (API keys, indexing format, embedding access) are deliberately not listed here
# because their detailed messages are what the person running the service needs to act on.
FRIENDLY_MESSAGES: dict[str, str] = {
    **dict.fromkeys(
        (
            "quote_not_verbatim",
            "review_claim_unsupported",
            "review_index_mismatch",
            "review_malformed_response",
            "review_schema_violation",
            "review_provider_error",
            "ambiguous_speaker_alias",
            "speaker_marker_not_cited",
            "citation_not_in_retrieved_evidence",
            "no_supported_observation",
            "chunk_not_retrieved",
            "turn_not_in_chunk",
            "passage_unresolved",
        ),
        VERIFY_FAILED,
    ),
    **dict.fromkeys(
        (
            "invalid_tool_response",
            "inconsistent_tool_call_ids",
            "unavailable_tool",
            "invalid_structured_output",
            "unexpected_error",
        ),
        PREPARE_FAILED,
    ),
    **dict.fromkeys(
        (
            "milvus_search_failed",
            "milvus_context_failed",
            "invalid_response_shape",
            "invalid_hit_shape",
            "hit_id_mismatch",
            "duplicate_hit_id",
            "invalid_context_response",
        ),
        SEARCH_FAILED,
    ),
    **dict.fromkeys(("tool_call_limit", "model_call_limit"), STEPS_EXHAUSTED),
    "absence_claim_from_partial_search": (
        "I couldn't find that in the passages I searched, so I can't say whether it was "
        "discussed. Try naming a specific topic, person or date."
    ),
    "context_budget_exceeded": (
        "That question needs more of the meeting than I can read at once. "
        "Try a narrower question or select fewer meetings."
    ),
    "cited_meeting_unavailable": "The meeting changed while I was answering. Please ask again.",
    "cited_turn_unavailable": "The meeting changed while I was answering. Please ask again.",
}


# Reasons where another attempt often succeeds because the model's own output was at fault, not
# the evidence, budget or configuration. Everything else fails fast without a second attempt.
RETRYABLE_REASONS = (
    frozenset(
        reason
        for reason, message in FRIENDLY_MESSAGES.items()
        if message in {VERIFY_FAILED, PREPARE_FAILED}
    )
    - {"unexpected_error"}
) | {"absence_claim_from_partial_search"}


def friendly_message(error: Exception) -> str:
    """Return end-user wording for a tagged failure reason, else the error's own safe message."""
    return FRIENDLY_MESSAGES.get(getattr(error, "reason", None), str(error))


def public_qa_error(error: Exception) -> tuple[dict, int]:
    """Keep failed services distinct from insufficient evidence and sanitize unexpected exceptions."""
    if isinstance(error, HTTPException):
        return {
            "code": error.name.lower().replace(" ", "_"),
            "message": error.description,
        }, error.code or 500
    for kind, code, status in (
        (QAConfigurationError, "qa_not_configured", 503),
        (QABudgetExceeded, "qa_budget_exceeded", 504),
        (EvidenceUnavailable, "evidence_unavailable", 409),
        (AnswerValidationError, "answer_not_verified", 502),
        (QAAgentError, "answer_service_unavailable", 503),
        (RetrievalError, "retrieval_unavailable", 503),
        (EmbeddingError, "embedding_unavailable", 503),
        (PrivacyError, "privacy_unavailable", 503),
    ):
        if isinstance(error, kind):
            return {"code": code, "message": friendly_message(error)}, status
    if isinstance(error, (sqlite3.Error, SQLAlchemyError)):
        return {
            "code": "storage_unavailable",
            "message": "Conversation storage is unavailable. Finish any pending database edits and retry.",
        }, 503
    return {
        "code": "qa_unavailable",
        "message": "The answer service could not complete this question. Retry using the same question.",
    }, 503
