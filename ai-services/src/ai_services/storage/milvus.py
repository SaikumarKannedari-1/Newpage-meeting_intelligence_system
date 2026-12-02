"""Manage a lazy Zilliz Cloud client and a read-only connectivity check."""

import logging
import weakref
from threading import RLock

import click
from flask import Flask
from grpc import RpcError
from pymilvus import MilvusClient, MilvusException

from ai_services.config.milvus import MilvusConfigurationError, MilvusSettings

logger = logging.getLogger(__name__)


class MilvusUnavailableError(RuntimeError):
    """Report connection failures without exposing SDK exceptions or authentication details."""


class MilvusConnection:
    """Reuse one lazily opened client per application with serialized initialization and cleanup."""

    def __init__(self, settings: MilvusSettings):
        """Store settings without opening sockets during Flask startup or normal SQLite requests."""
        self.settings = settings
        self._client = None
        self._lock = RLock()

    def get_client(self) -> MilvusClient:
        """Connect on first use, validate required credentials, and sanitize provider failures."""
        with self._lock:
            if self._client is not None:
                return self._client
            if not self.settings.uri or not self.settings.token.get_secret_value():
                raise MilvusConfigurationError(
                    "Set MILVUS_URI and MILVUS_TOKEN in ai-services/.env before connecting to Zilliz."
                )
            try:
                self._client = MilvusClient(
                    uri=self.settings.uri,
                    token=self.settings.token.get_secret_value(),
                    db_name=self.settings.db_name,
                    timeout=self.settings.timeout,
                )
            except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
                logger.error("Milvus connection failed error_type=%s", type(error).__name__)
                raise MilvusUnavailableError(
                    "Could not connect to Zilliz. Check the endpoint, token permissions, and network access."
                ) from None
            logger.info("Milvus client connected")
            return self._client

    def check(self) -> int:
        """Verify authenticated read access by listing collections without creating or modifying data."""
        with self._lock:
            client = self.get_client()
            try:
                collections = client.list_collections(timeout=self.settings.timeout)
            except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
                logger.error("Milvus connectivity check failed error_type=%s", type(error).__name__)
                self.close()
                raise MilvusUnavailableError(
                    "Zilliz connectivity check failed. Check database access, collection-list permissions, and network access."
                ) from None
            logger.info("Milvus connectivity check passed collections=%s", len(collections))
            return len(collections)

    def close(self) -> None:
        """Release the shared client once; permit a fresh connection on subsequent use."""
        with self._lock:
            client, self._client = self._client, None
            if client is not None:
                try:
                    client.close()
                except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
                    logger.warning(
                        "Milvus client cleanup failed error_type=%s", type(error).__name__
                    )


def init_milvus(app: Flask) -> None:
    """Register the connection and CLI check without requiring cloud access to serve existing routes."""
    connection = MilvusConnection(MilvusSettings.from_config(app.config))
    app.extensions["milvus"] = connection
    # A client lasts across requests; closing on app-context teardown would break reuse.
    weakref.finalize(app, connection.close)

    @app.cli.command("check-milvus")
    def check_milvus() -> None:
        """Check configured Zilliz read access and exit nonzero on configuration or service failure."""
        try:
            count = connection.check()
        except (MilvusConfigurationError, MilvusUnavailableError) as error:
            raise click.ClickException(str(error)) from None
        finally:
            connection.close()
        click.echo(
            f"Zilliz connection OK: database={connection.settings.db_name}, collections={count}."
        )


def log_milvus_startup_status(app: Flask) -> None:
    """Check authenticated read access once at startup without preventing SQLite-only operation."""
    connection = app.extensions["milvus"]
    if not connection.settings.uri or not connection.settings.token.get_secret_value():
        logger.warning(
            "Milvus startup check: NOT CONFIGURED. Set MILVUS_URI and MILVUS_TOKEN in ai-services/.env."
        )
        return
    logger.info("Milvus startup check: checking Zilliz connectivity...")
    try:
        count = connection.check()
    except (MilvusConfigurationError, MilvusUnavailableError) as error:
        logger.error("Milvus startup check: UNAVAILABLE. API startup will continue. %s", error)
        return
    logger.info("Milvus startup check: CONNECTED collections=%s", count)
