"""Define bounded draft answers for agent review before API-facing answer validation."""

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

logger = logging.getLogger(__name__)


class DraftCitation(BaseModel):
    """Refer to an issued chunk and an exact source turn rather than invented timestamps."""

    model_config = ConfigDict(extra="forbid", strict=True)
    # The 64-hex format is no longer enforced here: a malformed ID would reject the whole answer
    # even when the quote is right. Citations are resolved and verified downstream instead.
    chunk_id: str = Field(
        min_length=1,
        max_length=128,
        description="The 64-character hex chunk_id copied exactly from a search result. Never a meeting_id.",
    )
    turn_id: str = Field(
        min_length=1,
        max_length=120,
        description="A turn_id copied exactly from that same chunk's citations list.",
    )
    quote: str | None = Field(
        default=None,
        min_length=1,
        max_length=1200,
        description="A short exact quote copied from the cited turn's text.",
    )


class DraftClaim(BaseModel):
    """Separate cited observations from explicitly limited interpretations of missing evidence."""

    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=1200)
    kind: Literal["evidence", "limitation"] = Field(
        description="'evidence' for a supported observation (needs citations) or 'limitation'."
    )
    citations: list[DraftCitation] = Field(
        max_length=6,
        description="Required on every claim; use [] only for a limitation claim.",
    )
    missing_detail: Literal["deadline", "launch_date", "launch_time", "owner", "other"] = "other"

    @model_validator(mode="after")
    def require_evidence(self):
        """Require a citation for every claim presented as a supported observation."""
        if not self.text.strip() or (self.kind == "evidence" and not self.citations):
            raise ValueError("Evidence claims require source citations and nonempty text.")
        return self


class DraftAnswer(BaseModel):
    """Hold structured draft output; schema validity alone does not prove semantic support."""

    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answered", "insufficient_evidence"]
    claims: list[DraftClaim] = Field(min_length=1, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def relocate_misplaced_missing_detail(cls, data):
        """Move a ``missing_detail`` the model hoisted to the top level onto its limitation claims.

        The field is valid but belongs on each claim; models occasionally place it beside
        ``status``. Only that one known field is relocated, its value is still validated as a
        ``Literal`` on the claim, and every other unexpected field is still rejected.
        """
        if not isinstance(data, dict) or "missing_detail" not in data:
            return data
        data = dict(data)
        detail = data.pop("missing_detail")
        claims = data.get("claims")
        if isinstance(claims, list):
            data["claims"] = [
                {**claim, "missing_detail": claim.get("missing_detail", detail)}
                if isinstance(claim, dict) and claim.get("kind") == "limitation"
                else claim
                for claim in claims
            ]
        logger.info("qa.draft_normalized fix=missing_detail_moved_to_claims")
        return data
