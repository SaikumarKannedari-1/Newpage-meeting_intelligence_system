"""Validate server-owned guardrail settings without reflecting configured values."""

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_services.config.qa import QAConfigurationError


class GuardrailConfigurationError(QAConfigurationError):
    """Report unusable guardrail configuration; reported to operators like other Q&A settings."""


class GuardrailSettings(BaseModel):
    """Bound how input and output rails run: whether, how they fail, and how long they may take."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    mode: Literal["off", "shadow", "enforce"] = "off"
    on_error: Literal["open", "closed"] = "open"
    timeout: float = Field(default=10, gt=0, le=60)
    config_path: str = Field(default="config/guardrails", min_length=1, max_length=300)

    @classmethod
    def from_config(cls, config: Mapping) -> "GuardrailSettings":
        """Read GUARDRAILS_* names, normalizing case, and report any problem without echoing values."""
        values = {
            field: str(config[name]).strip()
            for field, name in (
                ("mode", "GUARDRAILS_MODE"),
                ("on_error", "GUARDRAILS_ON_ERROR"),
                ("timeout", "GUARDRAILS_TIMEOUT_SECONDS"),
                ("config_path", "GUARDRAILS_CONFIG_PATH"),
            )
            if config.get(name) not in (None, "")
        }
        for field in ("mode", "on_error"):
            if field in values:
                values[field] = values[field].lower()
        try:
            return cls(**values)
        except ValidationError:
            raise GuardrailConfigurationError(
                "Configure GUARDRAILS_MODE (off, shadow or enforce), GUARDRAILS_ON_ERROR "
                "(open or closed) and valid GUARDRAILS_* limits in ai-services/.env."
            ) from None
