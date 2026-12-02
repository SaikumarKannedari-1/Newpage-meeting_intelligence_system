"""Validate optional server-side Langfuse configuration without reflecting credentials."""

from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator


class LangfuseConfigurationError(ValueError):
    """Expose invalid setting names only; configuration values may contain credentials."""

    def __init__(self, fields: list[str]):
        """Store deterministic safe diagnostics for startup logs and the health-check command."""
        self.fields = tuple(sorted(set(fields)))
        super().__init__("Check backend Langfuse settings: " + ", ".join(self.fields) + ".")


class LangfuseSettings(BaseModel):
    """Keep credentials private and bound connection and shutdown waits."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, str_strip_whitespace=True)
    enabled: bool = False
    public_key: SecretStr = Field(default=SecretStr(""), repr=False)
    secret_key: SecretStr = Field(default=SecretStr(""), repr=False)
    base_url: str = ""
    environment: str = Field(default="development", pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$")
    timeout: float = Field(default=3, ge=0.1, le=10, allow_inf_nan=False)
    shutdown_timeout: float = Field(default=2, ge=0.1, le=10, allow_inf_nan=False)

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        """Accept Cloud or self-hosted HTTP endpoints without embedded credentials or query secrets."""
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use an HTTP(S) base URL without credentials, query or fragment.")
        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            raise ValueError("Use a valid server port.")
        return value.rstrip("/")

    @classmethod
    def from_config(cls, config) -> "LangfuseSettings":
        """Ignore unused values when disabled and report enabled configuration errors safely."""
        try:
            enabled = cls(enabled=config.get("LANGFUSE_ENABLED") or False).enabled
        except ValidationError:
            raise LangfuseConfigurationError(["LANGFUSE_ENABLED"]) from None
        if not enabled:
            return cls()
        names = {
            "public_key": "LANGFUSE_PUBLIC_KEY",
            "secret_key": "LANGFUSE_SECRET_KEY",
            "base_url": "LANGFUSE_BASE_URL",
            "environment": "LANGFUSE_TRACING_ENVIRONMENT",
            "timeout": "LANGFUSE_TIMEOUT",
            "shutdown_timeout": "LANGFUSE_SHUTDOWN_TIMEOUT",
        }
        try:
            result = cls(
                enabled=True,
                **{
                    field: value
                    for field, name in names.items()
                    if (value := config.get(name)) not in (None, "")
                },
            )
        except ValidationError as error:
            raise LangfuseConfigurationError(
                [names[item["loc"][0]] for item in error.errors()]
            ) from None
        missing = [
            name
            for name, value in (
                ("LANGFUSE_PUBLIC_KEY", result.public_key.get_secret_value()),
                ("LANGFUSE_SECRET_KEY", result.secret_key.get_secret_value()),
                ("LANGFUSE_BASE_URL", result.base_url),
            )
            if not value.strip()
        ]
        if missing:
            raise LangfuseConfigurationError(missing)
        return result
