"""Validate server-owned chat model configuration and bounded Q&A execution limits."""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError


class QAConfigurationError(ValueError):
    """Report invalid chat configuration without reflecting secrets or arbitrary input values."""


class QASettings(BaseModel):
    """Keep model credentials private and require an explicit tool-capable chat model."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,99}$")
    api_key: SecretStr = Field(repr=False)
    max_model_calls: int = Field(default=6, ge=2, le=10)
    max_tool_calls: int = Field(default=6, ge=1, le=10)
    timeout: float = Field(default=120, gt=0, le=300)
    chat_timeout: float = Field(default=30, gt=0, le=120)
    context_tokens: int = Field(default=24000, ge=2000, le=64000)
    output_tokens: int = Field(default=1500, ge=256, le=4096)
    auto_retries: int = Field(default=1, ge=0, le=2)

    @classmethod
    def from_config(cls, config: Mapping) -> "QASettings":
        """Reuse provider environment names and sanitize all settings validation failures."""
        try:
            result = cls(
                model=str(config.get("OPENAI_CHAT_MODEL") or "").strip(),
                api_key=str(config.get("OPENAI_API_KEY") or "").strip(),
                **{
                    field: config[name] if config.get(name) not in (None, "") else default
                    for field, name, default in (
                        ("max_model_calls", "QA_MAX_MODEL_CALLS", 6),
                        ("max_tool_calls", "QA_MAX_TOOL_CALLS", 6),
                        ("timeout", "QA_TIMEOUT_SECONDS", 120),
                        ("chat_timeout", "OPENAI_CHAT_TIMEOUT", 30),
                        ("context_tokens", "QA_MAX_CONTEXT_TOKENS", 24000),
                        ("output_tokens", "QA_MAX_OUTPUT_TOKENS", 1500),
                        ("auto_retries", "QA_AUTO_RETRIES", 1),
                    )
                },
            )
        except ValidationError:
            raise QAConfigurationError(
                "Configure OPENAI_CHAT_MODEL and valid backend Q&A limits in ai-services/.env."
            ) from None
        if not result.api_key.get_secret_value():
            raise QAConfigurationError(
                "Configure OPENAI_API_KEY in the backend environment before asking questions."
            )
        return result
