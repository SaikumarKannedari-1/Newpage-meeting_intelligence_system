"""Validate server-side SQLite connection options without exposing configuration values."""

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class SQLiteSettings(BaseModel):
    """Keep the connection and busy-lock wait bounded and consistent across connections."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    timeout: float = Field(default=10.0, gt=0, le=60, allow_inf_nan=False)

    @classmethod
    def from_config(cls, config) -> "SQLiteSettings":
        """Parse the optional timeout and report invalid settings without echoing their values."""
        value = config.get("SQLITE_TIMEOUT")
        try:
            return cls(timeout=10.0 if value in (None, "") else value)
        except ValidationError:
            raise ValueError(
                "SQLITE_TIMEOUT must be a number greater than 0 and at most 60 seconds."
            ) from None
