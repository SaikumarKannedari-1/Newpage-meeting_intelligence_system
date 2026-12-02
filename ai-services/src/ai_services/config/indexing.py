"""Validate bounded embedding batches and Milvus visibility checks from backend settings."""

from pydantic import BaseModel, ConfigDict, Field, ValidationError

SETTINGS = {
    "batch_size": "EMBEDDING_BATCH_SIZE",
    "embedding_timeout": "OPENAI_EMBEDDING_TIMEOUT",
    "verify_attempts": "MILVUS_VERIFY_ATTEMPTS",
    "verify_interval": "MILVUS_VERIFY_INTERVAL",
}


class IndexingSettings(BaseModel):
    """Bound provider request sizes, timeouts and visibility retries without hidden write retries."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    batch_size: int = Field(default=32, ge=1, le=64)
    embedding_timeout: float = Field(default=30, gt=0, le=120, allow_inf_nan=False)
    verify_attempts: int = Field(default=5, ge=1, le=10)
    verify_interval: float = Field(default=0.5, ge=0, le=5, allow_inf_nan=False)

    @classmethod
    def from_config(cls, config) -> "IndexingSettings":
        """Validate named environment settings without echoing invalid or sensitive input values."""
        values = {
            field: config[name]
            for field, name in SETTINGS.items()
            if config.get(name) not in (None, "")
        }
        try:
            return cls(**values)
        except ValidationError as error:
            fields = sorted({SETTINGS[item["loc"][0]] for item in error.errors()})
            raise ValueError("Invalid indexing settings: " + ", ".join(fields) + ".") from None
