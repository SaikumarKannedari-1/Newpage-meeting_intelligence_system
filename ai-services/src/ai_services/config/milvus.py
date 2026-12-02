"""Validate backend-only settings for a TLS connection to Zilliz Cloud."""

from collections.abc import Mapping
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator


class MilvusConfigurationError(ValueError):
    """Report missing or invalid settings without including credentials or endpoint values."""


class MilvusSettings(BaseModel):
    """Hold validated connection settings while hiding secrets from representations."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, str_strip_whitespace=True)

    uri: str = Field(default="", repr=False)
    token: SecretStr = Field(default=SecretStr(""), repr=False)
    db_name: str = Field(default="default", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=255)
    collection_name: str = Field(
        default="meeting_transcript_chunks", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$", max_length=255
    )
    embedding_dimension: int | None = Field(default=None, gt=0)
    timeout: float = Field(default=10.0, gt=0, le=60, allow_inf_nan=False)

    @field_validator("uri")
    @classmethod
    def validate_uri(cls, value: str) -> str:
        """Accept a blank setting or an HTTPS cluster endpoint with credentials kept separate."""
        if not value:
            return value
        try:
            parsed = urlsplit(value)
            valid = (
                parsed.scheme == "https"
                and parsed.hostname
                and parsed.port != 0
                and parsed.username is None
                and parsed.password is None
                and parsed.path in {"", "/"}
                and not parsed.query
                and not parsed.fragment
                and not any(character.isspace() for character in value)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Use the HTTPS cluster endpoint; provide credentials in MILVUS_TOKEN.")
        return value

    @classmethod
    def from_config(cls, config: Mapping) -> "MilvusSettings":
        """Read Flask overrides and environment defaults without exposing invalid setting values."""
        timeout = config.get("MILVUS_TIMEOUT")
        dimension = config.get("MILVUS_EMBEDDING_DIMENSION")
        if isinstance(dimension, str) and not dimension.strip():
            dimension = None
        try:
            return cls(
                uri=config.get("MILVUS_URI") or "",
                token=str(config.get("MILVUS_TOKEN") or "").strip(),
                db_name=config.get("MILVUS_DB_NAME") or "default",
                collection_name=config.get("MILVUS_COLLECTION_NAME") or "meeting_transcript_chunks",
                embedding_dimension=dimension,
                timeout=10.0 if timeout is None or timeout == "" else timeout,
            )
        except ValidationError as error:
            fields = sorted({"MILVUS_" + str(item["loc"][0]).upper() for item in error.errors()})
            raise MilvusConfigurationError(
                f"Invalid Milvus settings: {', '.join(fields)}. Check the backend .env example."
            ) from None
