"""Validate conversation requests without accepting model or provider settings."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RequestBody(BaseModel):
    """Reject unexpected fields and trim text at the API boundary."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)


class CreateConversation(RequestBody):
    """Allow an optional title when creating an empty conversation."""

    title: str = Field(default="New conversation", min_length=1, max_length=160)
    sessionid: str | None = None

    @field_validator("sessionid")
    @classmethod
    def validate_session_id(cls, value: str | None) -> str | None:
        """Accept a stable client chat UUID so the first upload can be retried before its response arrives."""
        return str(UUID(value)) if value is not None else None


class RenameConversation(RequestBody):
    """Require a nonempty replacement title."""

    title: str = Field(min_length=1, max_length=160)


class CreateMessage(RequestBody):
    """Retain legacy saves and accept explicitly scoped idempotent Q&A requests."""

    content: str = Field(min_length=1, max_length=10_000)
    meetingIds: list[str] | None = Field(default=None, min_length=1, max_length=10)
    requestId: str | None = None

    @model_validator(mode="after")
    def validate_question(self):
        """Require canonical scope/request UUIDs and the agent's bounded question length."""
        if self.meetingIds is None and self.requestId is None:
            return self
        if self.meetingIds is None or self.requestId is None or len(self.content) > 2000:
            raise ValueError(
                "Q&A requires meetingIds, requestId and a question of at most 2000 characters."
            )
        self.requestId = str(UUID(self.requestId))
        self.meetingIds = [str(UUID(value)) for value in self.meetingIds]
        if len(set(self.meetingIds)) != len(self.meetingIds):
            raise ValueError("Select distinct meetings.")
        return self
