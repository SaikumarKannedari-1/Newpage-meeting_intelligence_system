"""Validate the embedding configuration required by transcript ingestion without calling a model."""

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
TRANSCRIPT_COLLECTION = "meeting_transcript_chunks"


class IngestionConfigurationError(ValueError):
    """Describe configuration problems without including secret values."""


class EmbeddingSettings(BaseModel):
    """Hold server-only embedding settings with a hidden API key and validated numeric dimension."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, str_strip_whitespace=True)
    model: str = EMBEDDING_MODEL
    dimension: int = Field(default=EMBEDDING_DIMENSION, gt=0)
    api_key: SecretStr = Field(default=SecretStr(""), repr=False)

    @classmethod
    def from_config(cls, config: Mapping) -> "EmbeddingSettings":
        """Read existing setting names and enforce the approved model/dimension without exposing credentials."""
        try:
            result = cls(
                model=config.get("OPENAI_EMBEDDING_MODEL") or EMBEDDING_MODEL,
                dimension=EMBEDDING_DIMENSION
                if config.get("MILVUS_EMBEDDING_DIMENSION") in (None, "")
                else config.get("MILVUS_EMBEDDING_DIMENSION"),
                api_key=str(config.get("OPENAI_API_KEY") or "").strip(),
            )
        except ValidationError as error:
            names = {
                "model": "OPENAI_EMBEDDING_MODEL",
                "dimension": "MILVUS_EMBEDDING_DIMENSION",
                "api_key": "OPENAI_API_KEY",
            }
            fields = sorted({names[item["loc"][0]] for item in error.errors()})
            raise IngestionConfigurationError(
                "Invalid ingestion configuration fields: " + ", ".join(fields) + "."
            ) from None
        if result.model != EMBEDDING_MODEL:
            actual = (
                result.model
                if result.model.startswith("text-embedding-") and len(result.model) < 64
                else "unsupported value"
            )
            raise IngestionConfigurationError(
                f"OPENAI_EMBEDDING_MODEL: expected {EMBEDDING_MODEL}, actual {actual}."
            )
        if result.dimension != EMBEDDING_DIMENSION:
            raise IngestionConfigurationError(
                f"MILVUS_EMBEDDING_DIMENSION: expected {EMBEDDING_DIMENSION}, actual {result.dimension}."
            )
        if not result.api_key.get_secret_value():
            raise IngestionConfigurationError(
                "OPENAI_API_KEY is not configured. Set it only in the backend environment."
            )
        collection = config.get("MILVUS_COLLECTION_NAME") or TRANSCRIPT_COLLECTION
        if collection != TRANSCRIPT_COLLECTION:
            raise IngestionConfigurationError(
                f"MILVUS_COLLECTION_NAME must be {TRANSCRIPT_COLLECTION}; the configured collection is different. Existing collections were not changed."
            )
        return result
