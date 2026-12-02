"""Manage Zilliz connectivity, read-only validation, and explicit collection provisioning helpers."""

import logging
import weakref
from threading import RLock

import click
from flask import Flask
from grpc import RpcError
from pymilvus import MilvusClient, MilvusException

from ai_services.config.milvus import MilvusConfigurationError, MilvusSettings
from ai_services.config.milvus_schema import build_collection_indexes, build_collection_schema
from ai_services.config.milvus_validation import MilvusSchemaMismatch, collection_issues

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

    def validate_collection(self, dimension: int = 1536) -> dict:
        """Read and compare schema and index metadata without creating or modifying anything."""
        with self._lock:
            client = self.get_client()
            name = self.settings.collection_name
            try:
                if not client.has_collection(collection_name=name, timeout=self.settings.timeout):
                    raise MilvusSchemaMismatch(
                        [
                            f"collection {name}: expected present, actual missing; no collection was created"
                        ]
                    )
                description = client.describe_collection(
                    collection_name=name, timeout=self.settings.timeout
                )
                names = client.list_indexes(collection_name=name, timeout=self.settings.timeout)
                if not isinstance(names, list):
                    raise MilvusSchemaMismatch(
                        ["index metadata: expected an index-name list, actual invalid"]
                    )
                indexes = [
                    client.describe_index(
                        collection_name=name, index_name=index_name, timeout=self.settings.timeout
                    )
                    for index_name in names
                ]
            except MilvusSchemaMismatch:
                raise
            except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
                logger.error("Milvus metadata read failed error_type=%s", type(error).__name__)
                self.close()
                raise MilvusUnavailableError(
                    "Could not read Zilliz collection metadata. Check read permissions and network access."
                ) from None
            issues = collection_issues(description, indexes, dimension)
            if issues:
                raise MilvusSchemaMismatch(issues)
            logger.info(
                "Milvus collection validation: COMPATIBLE collection=%s dimension=%s",
                name,
                dimension,
            )
            return {
                "collection": name,
                "dimension": dimension,
                "indexes": len(indexes),
                "readOnly": True,
            }

    def ensure_collection(self) -> str:
        """Keep existing collections or create transcript fields and indexes with the configured dimension."""
        with self._lock:
            client = self.get_client()
            name = self.settings.collection_name
            logger.info("Milvus collection check: CHECKING collection=%s", name)
            try:
                if client.has_collection(collection_name=name, timeout=self.settings.timeout):
                    logger.info(
                        "Milvus collection check: EXISTS collection=%s; creation skipped", name
                    )
                    return "exists"
                schema = build_collection_schema(self.settings.embedding_dimension)
                if schema is None:
                    logger.warning(
                        "Milvus collection check: DEFERRED collection=%s is missing; set MILVUS_EMBEDDING_DIMENSION to the embedding model output size",
                        name,
                    )
                    return "deferred"
                logger.info("Milvus collection check: CREATING collection=%s", name)
                indexes = build_collection_indexes()
                try:
                    client.create_collection(
                        collection_name=name,
                        schema=schema,
                        index_params=indexes,
                        timeout=self.settings.timeout,
                    )
                except MilvusException:
                    # Another worker may create the collection between our existence check and create.
                    if not client.has_collection(
                        collection_name=name, timeout=self.settings.timeout
                    ):
                        raise
                    if not self._has_expected_indexes(client, name):
                        logger.warning(
                            "Milvus collection exists after a creation error but required indexes are incomplete; initialization is not confirmed"
                        )
                        raise
                    logger.info(
                        "Milvus collection check: EXISTS collection=%s; created by another worker",
                        name,
                    )
                    return "exists"
            except (MilvusException, RpcError, OSError, ValueError, RuntimeError) as error:
                logger.error(
                    "Milvus collection initialization failed error_type=%s", type(error).__name__
                )
                self.close()
                raise MilvusUnavailableError(
                    "Could not initialize the Milvus collection. Check collection permissions and the supplied schema."
                ) from None
            logger.info("Milvus collection check: CREATED collection=%s", name)
            return "created"

    def _has_expected_indexes(self, client: MilvusClient, name: str) -> bool:
        """Avoid treating a partially created collection as a successful concurrent creation."""
        names = client.list_indexes(collection_name=name, timeout=self.settings.timeout)
        actual = set()
        for index_name in names:
            details = client.describe_index(
                collection_name=name, index_name=index_name, timeout=self.settings.timeout
            )
            if details.get("state") == "Failed":
                return False
            actual.add(
                (details.get("field_name"), details.get("index_type"), details.get("metric_type"))
            )
        expected = {
            (index.field_name, index.index_type, index.to_dict().get("metric_type"))
            for index in build_collection_indexes()
        }
        return expected.issubset(actual)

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
    """Check connectivity and existing schema without modifying collections or preventing history access."""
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
    try:
        connection.validate_collection()
    except (MilvusConfigurationError, MilvusUnavailableError, MilvusSchemaMismatch) as error:
        logger.error(
            "Milvus collection validation: NOT READY. API startup will continue. %s", error
        )
