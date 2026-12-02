"""Check ingestion dependencies using configuration and read-only collection metadata."""

import logging

from ai_services.config.embeddings import EmbeddingSettings, IngestionConfigurationError
from ai_services.config.milvus import MilvusConfigurationError
from ai_services.config.milvus_validation import MilvusSchemaMismatch
from ai_services.storage.milvus import MilvusUnavailableError

logger = logging.getLogger(__name__)


class IngestionNotReady(RuntimeError):
    """Carry safe, actionable issues without exposing provider exceptions or credentials."""

    def __init__(self, issues: list[str]):
        """Retain individual diagnostics for API responses and command-line checks."""
        self.issues = issues
        super().__init__("Transcript ingestion is not ready. " + "; ".join(issues))


class IngestionPreflight:
    """Validate each new upload against current metadata without model calls or remote writes."""

    def __init__(self, config, milvus):
        """Keep server settings and the shared connection outside any workflow state."""
        self.config = config
        self.milvus = milvus

    def require_ready(self) -> dict:
        """Require the approved embedding settings and an existing compatible collection."""
        try:
            settings = EmbeddingSettings.from_config(self.config)
            report = self.milvus.validate_collection(settings.dimension)
        except MilvusSchemaMismatch as error:
            raise IngestionNotReady(error.issues) from None
        except (
            IngestionConfigurationError,
            MilvusConfigurationError,
            MilvusUnavailableError,
        ) as error:
            raise IngestionNotReady([str(error)]) from None
        logger.info(
            "Ingestion preflight: READY model=%s dimension=%s", settings.model, settings.dimension
        )
        return {
            "status": "ready",
            "model": settings.model,
            **report,
            "openaiCredentialCheck": "presence_only",
        }


def build_ingestion_preflight(config, milvus):
    """Build the real dependency checker; tests can explicitly inject an offline implementation."""
    return IngestionPreflight(config, milvus)
