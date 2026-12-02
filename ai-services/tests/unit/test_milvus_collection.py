"""Verify conditional startup collection initialization without changing a live cluster."""

import logging
from unittest.mock import Mock

import pytest
from pymilvus import DataType, FunctionType, MilvusException

from ai_services.app import create_app
from ai_services.config.milvus import MilvusConfigurationError, MilvusSettings
from ai_services.config.milvus_schema import build_collection_indexes, build_collection_schema
from ai_services.storage import milvus
from ai_services.storage.milvus import MilvusConnection, MilvusUnavailableError


@pytest.fixture
def collection_connection(monkeypatch):
    """Mock all SDK operations while retaining actual collection lifecycle logic."""
    client = Mock()
    client.has_collection.return_value = False
    client.list_collections.return_value = []
    monkeypatch.setattr(milvus, "MilvusClient", Mock(return_value=client))
    connection = MilvusConnection(
        MilvusSettings(
            uri="https://cluster.example.test",
            token="private-token",
            collection_name="test_transcripts",
            timeout=3,
        )
    )
    yield connection, client
    connection.close()


def test_schema_waits_for_embedding_dimension():
    """Require the model output dimension instead of silently assuming one."""
    assert build_collection_schema(None) is None


@pytest.mark.parametrize("dimension", [384, 1536, 3072])
def test_supplied_schema_has_exact_fields_and_bm25_function(dimension):
    """Build the user's complete schema using the real SDK without opening a connection."""
    schema = build_collection_schema(dimension).to_dict()
    assert schema["auto_id"] is False
    assert schema["enable_dynamic_field"] is False
    fields = {field["name"]: field for field in schema["fields"]}
    assert set(fields) == {
        "chunk_id",
        "tenantid",
        "sessionid",
        "meeting_id",
        "chunk_index",
        "chunk_text",
        "dense_vector",
        "sparse_vector",
        "meta_data",
    }
    assert fields["chunk_id"]["is_primary"] is True
    assert fields["chunk_id"]["params"]["max_length"] == 64
    for name in ("tenantid", "sessionid", "meeting_id"):
        assert fields[name]["type"] == DataType.VARCHAR
        assert fields[name]["params"]["max_length"] == 36
    assert fields["chunk_index"]["type"] == DataType.INT32
    assert fields["chunk_text"]["params"] == {"max_length": 16384, "enable_analyzer": True}
    assert fields["dense_vector"]["type"] == DataType.FLOAT_VECTOR
    assert fields["dense_vector"]["params"]["dim"] == dimension

    assert fields["sparse_vector"]["type"] == DataType.SPARSE_FLOAT_VECTOR
    assert fields["sparse_vector"]["is_function_output"] is True
    assert fields["meta_data"]["type"] == DataType.JSON
    function = schema["functions"][0]
    assert function["name"] == "transcript_bm25"
    assert function["type"] == FunctionType.BM25
    assert function["input_field_names"] == ["chunk_text"]
    assert function["output_field_names"] == ["sparse_vector"]


def test_dense_and_sparse_indexes_match_supplied_schema():
    """Construct real SDK index parameters with the requested algorithms and metrics."""
    indexes = {index.field_name: index.to_dict() for index in build_collection_indexes()}
    assert set(indexes) == {"dense_vector", "sparse_vector"}
    assert indexes["dense_vector"]["index_type"] == "AUTOINDEX"
    assert indexes["dense_vector"]["metric_type"] == "COSINE"
    assert indexes["sparse_vector"]["index_type"] == "SPARSE_INVERTED_INDEX"
    assert indexes["sparse_vector"]["metric_type"] == "BM25"


def test_existing_collection_is_left_unchanged(collection_connection, monkeypatch, caplog):
    """Skip schema construction and every write when the collection already exists."""
    connection, client = collection_connection
    client.has_collection.return_value = True
    builder = Mock()
    monkeypatch.setattr(milvus, "build_collection_schema", builder)
    with caplog.at_level(logging.INFO, logger="ai_services"):
        assert connection.ensure_collection() == "exists"
    client.has_collection.assert_called_once_with(collection_name="test_transcripts", timeout=3)
    builder.assert_not_called()
    assert [call[0] for call in client.method_calls] == ["has_collection"]
    assert "EXISTS collection=test_transcripts" in caplog.text


def test_missing_collection_without_dimension_is_deferred(collection_connection, caplog):
    """Log an actionable pending state without guessing the embedding size."""
    connection, client = collection_connection
    assert connection.ensure_collection() == "deferred"
    client.create_collection.assert_not_called()
    assert "DEFERRED collection=test_transcripts" in caplog.text
    assert "MILVUS_EMBEDDING_DIMENSION" in caplog.text


def test_create_only_after_missing_check_and_do_not_repeat(
    collection_connection, monkeypatch, caplog
):
    """Pass the future supplied schema to the SDK and skip creation on later startup checks."""
    connection, client = collection_connection
    client.has_collection.side_effect = [False, True]
    schema = object()
    monkeypatch.setattr(milvus, "build_collection_schema", Mock(return_value=schema))
    with caplog.at_level(logging.INFO, logger="ai_services"):
        assert connection.ensure_collection() == "created"
        assert connection.ensure_collection() == "exists"
    client.create_collection.assert_called_once()
    arguments = client.create_collection.call_args.kwargs
    assert arguments["collection_name"] == "test_transcripts"
    assert arguments["schema"] is schema
    assert arguments["timeout"] == 3
    assert [index.to_dict() for index in arguments["index_params"]] == [
        index.to_dict() for index in build_collection_indexes()
    ]
    assert [call[0] for call in client.method_calls] == [
        "has_collection",
        "create_collection",
        "has_collection",
    ]
    assert "CREATED collection=test_transcripts" in caplog.text


def test_parallel_worker_creation_is_tolerated(collection_connection, monkeypatch, caplog):
    """Accept the collection if another worker creates it after our initial absence check."""
    connection, client = collection_connection
    client.has_collection.side_effect = [False, True]
    client.create_collection.side_effect = MilvusException(message="private-token")
    client.list_indexes.return_value = ["dense", "sparse"]
    client.describe_index.side_effect = [index.to_dict() for index in build_collection_indexes()]
    monkeypatch.setattr(milvus, "build_collection_schema", Mock(return_value=object()))
    with caplog.at_level(logging.INFO, logger="ai_services"):
        assert connection.ensure_collection() == "exists"
    assert "created by another worker" in caplog.text
    assert "private-token" not in caplog.text


def test_partial_index_creation_is_not_mistaken_for_a_parallel_success(
    collection_connection, monkeypatch
):
    """Report failure when create leaves a collection behind without both required indexes."""
    connection, client = collection_connection
    client.has_collection.side_effect = [False, True]
    client.create_collection.side_effect = MilvusException(message="index build failed")
    client.list_indexes.return_value = ["dense"]
    client.describe_index.return_value = next(iter(build_collection_indexes())).to_dict()
    monkeypatch.setattr(milvus, "build_collection_schema", Mock(return_value=object()))
    with pytest.raises(MilvusUnavailableError):
        connection.ensure_collection()


@pytest.mark.parametrize("failure", ["check", "create", "race_recheck"])
def test_collection_failures_are_safe_and_retryable(
    collection_connection, monkeypatch, caplog, failure
):
    """Reset failed clients and hide provider details for metadata and creation failures."""
    connection, client = collection_connection
    monkeypatch.setattr(milvus, "build_collection_schema", Mock(return_value=object()))
    if failure == "check":
        client.has_collection.side_effect = RuntimeError("private-token")
    elif failure == "create":
        client.create_collection.side_effect = MilvusException(message="private-token")
    else:
        client.create_collection.side_effect = MilvusException(message="private-token")
        client.has_collection.side_effect = [False, RuntimeError("private-token")]
    with pytest.raises(MilvusUnavailableError) as result:
        connection.ensure_collection()
    assert "private-token" not in str(result.value) + caplog.text
    client.close.assert_called_once()


@pytest.mark.parametrize("name", ["bad-name", "a/b", "123name", "x" * 256])
def test_collection_name_is_validated(name):
    """Reject invalid collection identifiers before reaching the SDK."""
    with pytest.raises(MilvusConfigurationError, match="MILVUS_COLLECTION_NAME"):
        MilvusSettings.from_config({"MILVUS_COLLECTION_NAME": name})


@pytest.mark.parametrize("failure", [False, True])
def test_collection_initialization_runs_during_startup_and_failure_is_nonfatal(
    tmp_path, collection_connection, monkeypatch, caplog, failure
):
    """Validate startup metadata without creating collections and keep SQLite routes available."""
    _, client = collection_connection
    client.has_collection.return_value = True
    client.describe_collection.return_value = build_collection_schema(1536).to_dict()
    client.list_indexes.return_value = ["dense", "sparse"]
    client.describe_index.side_effect = [
        {**index.to_dict(), "state": "Finished"} for index in build_collection_indexes()
    ]
    if failure:
        client.has_collection.side_effect = RuntimeError("private-token")
    with caplog.at_level(logging.INFO, logger="ai_services"):
        app = create_app(
            {
                "DATABASE_URL": f"sqlite:///{tmp_path / 'collection-startup.sqlite3'}",
                "MILVUS_URI": "https://cluster.example.test",
                "MILVUS_TOKEN": "private-token",
                "MILVUS_COLLECTION_NAME": "test_transcripts",
                "MILVUS_CHECK_ON_STARTUP": True,
            }
        )
        try:
            assert app.test_client().get("/api/conversations").status_code == 200
            assert "Milvus startup check: CONNECTED" in caplog.text
            if failure:
                assert "Milvus collection validation: NOT READY" in caplog.text
                client.create_collection.assert_not_called()
            else:
                assert "COMPATIBLE collection=test_transcripts" in caplog.text
                client.create_collection.assert_not_called()
            assert "private-token" not in caplog.text
        finally:
            app.extensions["milvus"].close()
            app.extensions["conversation_store"].engine.dispose()
