"""Generate validated dense embeddings for protected transcript text using the OpenAI SDK."""

import logging
from math import isfinite

from openai import OpenAI, OpenAIError

from ai_services.config.embeddings import EMBEDDING_DIMENSION, EmbeddingSettings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """Describe safe embedding failures without retaining provider exceptions or transcript text."""


def provider_failure(error: BaseException) -> tuple[str, str]:
    """Classify trusted status/code signals without reflecting the provider's potentially sensitive message."""
    status = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    if code is None:
        body = getattr(error, "body", None)
        if isinstance(body, dict):
            detail = body.get("error", body)
            code = detail.get("code") if isinstance(detail, dict) else None
    known = {
        "invalid_api_key",
        "insufficient_permissions",
        "model_not_found",
        "insufficient_quota",
        "rate_limit_exceeded",
        "permission_denied",
        "unsupported_country_region_territory",
        "ip_not_authorized",
    }
    code = code if isinstance(code, str) and code in known else "unknown"
    if code == "ip_not_authorized":
        message = "OpenAI rejected this server's IP address. Check the organization/project IP allowlist before retrying."
    elif status == 401 or code == "invalid_api_key":
        message = "OpenAI authentication failed (401). The backend API key is invalid, revoked or belongs to a different account/project. Correct OPENAI_API_KEY in ai-services/.env, restart the backend and worker, then retry indexing."
    elif code == "unsupported_country_region_territory":
        message = "OpenAI rejected requests from this server's country or region. Check supported regions and your network configuration."
    elif status == 403:
        message = "OpenAI denied embedding access (403). Check the API key's embedding endpoint permissions and project/user access."
    elif status == 404:
        message = "The embedding model is unavailable to this backend project. Check model access for text-embedding-3-small."
    elif status == 429:
        message = "OpenAI embedding rate or quota limit reached. Check quota and retry later."
    else:
        message = (
            "OpenAI embedding request failed. Check service availability and retry this meeting."
        )
    return code, message


def validate_vectors(vectors, expected_count: int, dimension: int = EMBEDDING_DIMENSION) -> None:
    """Require one finite, nonzero vector of the expected size for every input chunk."""
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise EmbeddingError(
            "Embedding response did not contain exactly one vector per input chunk."
        )
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != dimension:
            raise EmbeddingError(f"Embedding response vector dimension must be {dimension}.")
        try:
            valid = all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)
                for value in vector
            )
        except (OverflowError, TypeError):
            valid = False
        if not valid or not any(value != 0 for value in vector):
            raise EmbeddingError("Embedding response contains invalid, nonfinite or zero vectors.")


class OpenAIEmbedder:
    """Keep the server-only client and raw vectors outside workflow state and persistence."""

    def __init__(self, settings: EmbeddingSettings, timeout: float = 30, *, client=None):
        """Build a bounded client with SDK retries disabled so job retries remain explicit."""
        self.settings = settings
        try:
            self.client = (
                client
                if client is not None
                else OpenAI(
                    api_key=settings.api_key.get_secret_value(), timeout=timeout, max_retries=0
                )
            )
        except (OpenAIError, OSError, ValueError, RuntimeError) as error:
            logger.error("OpenAI embedding client setup failed error_type=%s", type(error).__name__)
            raise EmbeddingError(
                "OpenAI embedding client could not initialize. Check backend provider settings."
            ) from None

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Send the exact prepared text and validate response indices, model and vector shape."""
        if (
            not texts
            or len(texts) > 64
            or any(not isinstance(text, str) or not text.strip() for text in texts)
        ):
            raise EmbeddingError("Embed between 1 and 64 nonempty protected chunks per batch.")
        try:
            # Default output size is 1536; do not transform text or request a reduced dimension.
            response = self.client.embeddings.create(
                model=self.settings.model,
                input=texts,
                encoding_format="float",
            )
        except (OpenAIError, OSError, ValueError, RuntimeError) as error:
            status = getattr(error, "status_code", None)
            provider_code, message = provider_failure(error)
            logger.error(
                "OpenAI embedding request failed error_type=%s http_status=%s provider_code=%s model=%s",
                type(error).__name__,
                status if type(status) is int else "-",
                provider_code,
                self.settings.model,
            )
            raise EmbeddingError(message) from None
        if getattr(response, "model", None) != self.settings.model:
            raise EmbeddingError(
                "Embedding response model does not match the configured embedding model."
            )
        data = getattr(response, "data", None)
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError(
                "Embedding response did not contain exactly one vector per input chunk."
            )
        vectors = [None] * len(texts)
        for item in data:
            index = getattr(item, "index", None)
            if type(index) is not int or not 0 <= index < len(texts) or vectors[index] is not None:
                raise EmbeddingError(
                    "Embedding response contains duplicate or invalid input indices."
                )
            vectors[index] = getattr(item, "embedding", None)
        validate_vectors(vectors, len(texts), self.settings.dimension)
        logger.info(
            "OpenAI embeddings generated model=%s chunks=%s dimension=%s",
            self.settings.model,
            len(vectors),
            self.settings.dimension,
        )
        return vectors

    def close(self) -> None:
        """Release the HTTP pool after an explicit command or worker process finishes."""
        try:
            self.client.close()
        except (OpenAIError, OSError, ValueError, RuntimeError) as error:
            logger.warning(
                "OpenAI embedding client cleanup failed error_type=%s", type(error).__name__
            )
