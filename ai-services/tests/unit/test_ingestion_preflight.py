"""Exercise ingestion configuration and read-only SDK validation without provider access."""

from copy import deepcopy
from unittest.mock import Mock

import pytest
from pymilvus import DataType, MilvusException

from ai_services.config.embeddings import EmbeddingSettings, IngestionConfigurationError
from ai_services.config.milvus import MilvusSettings
from ai_services.config.milvus_schema import build_collection_indexes, build_collection_schema
from ai_services.config.milvus_validation import MilvusSchemaMismatch, collection_issues
from ai_services.ingestion.preflight import IngestionNotReady, IngestionPreflight
from ai_services.storage.milvus import MilvusConnection


def metadata():
    """Build SDK-shaped metadata using the checked-in schema and finished indexes."""
    return build_collection_schema(1536).to_dict(), [
        {**index.to_dict(), "state": "Finished"} for index in build_collection_indexes()
    ]


@pytest.mark.parametrize(
    "key,value,issue",
    [
        ("OPENAI_API_KEY", "", "OPENAI_API_KEY"),
        ("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large", "expected text-embedding-3-small"),
        ("MILVUS_EMBEDDING_DIMENSION", 3072, "expected 1536"),
        ("MILVUS_EMBEDDING_DIMENSION", 0, "MILVUS_EMBEDDING_DIMENSION"),
        ("MILVUS_EMBEDDING_DIMENSION", "secret-value", "MILVUS_EMBEDDING_DIMENSION"),
        ("MILVUS_COLLECTION_NAME", "another_collection", "meeting_transcript_chunks"),
    ],
)
def test_configuration_contract_is_safe(key, value, issue):
    """Reject incompatible settings and missing keys without leaking raw invalid values."""
    with pytest.raises(IngestionConfigurationError, match=issue) as result:
        EmbeddingSettings.from_config({"OPENAI_API_KEY": "private-key", key: value})
    assert "private-key" not in str(result.value)
    assert "secret-value" not in str(result.value)


def test_default_model_dimension_and_secret_repr():
    """Use the approved default dimension and keep the key out of representations."""
    settings = EmbeddingSettings.from_config({"OPENAI_API_KEY": "private-key"})
    assert settings.model == "text-embedding-3-small"
    assert settings.dimension == 1536
    assert "private-key" not in repr(settings)


@pytest.mark.parametrize(
    "mutation,expected",
    [
        ("dimension", "dense_vector.dim: expected 1536, actual 3072"),
        ("primary", "chunk_id.is_primary"),
        ("analyzer", "chunk_text.enable_analyzer"),
        ("length", "tenantid.max_length"),
        ("type", "chunk_index.type: expected INT32, actual INT64"),
        ("dynamic", "enable_dynamic_field"),
        ("auto", "auto_id"),
        ("function", "transcript_bm25.input_field_names"),
        ("missing", "field meta_data"),
        ("metric", "dense_vector.metric_type: expected COSINE, actual IP"),
        ("index_type", "sparse_vector.index_type"),
        ("building", "dense_vector.index_state"),
        ("index_missing", "sparse_vector.index"),
    ],
)
def test_precise_schema_and_index_mismatches(mutation, expected):
    """Report each incompatible field or index without changing the supplied metadata."""
    schema, indexes = metadata()
    fields = {field["name"]: field for field in schema["fields"]}
    if mutation == "dimension":
        fields["dense_vector"]["params"]["dim"] = 3072
    elif mutation == "primary":
        fields["chunk_id"]["is_primary"] = False
    elif mutation == "analyzer":
        fields["chunk_text"]["params"]["enable_analyzer"] = False
    elif mutation == "length":
        fields["tenantid"]["params"]["max_length"] = 10
    elif mutation == "type":
        fields["chunk_index"]["type"] = DataType.INT64
    elif mutation == "dynamic":
        schema["enable_dynamic_field"] = True
    elif mutation == "auto":
        schema["auto_id"] = True
    elif mutation == "function":
        schema["functions"][0]["input_field_names"] = ["wrong_field"]
    elif mutation == "missing":
        schema["fields"].remove(fields["meta_data"])
    elif mutation == "metric":
        indexes[0]["metric_type"] = "IP"
    elif mutation == "index_type":
        indexes[1]["index_type"] = "SPARSE_WAND"
    elif mutation == "building":
        indexes[0]["state"] = "InProgress"
    else:
        indexes.pop()
    before = deepcopy((schema, indexes))
    assert any(expected in issue for issue in collection_issues(schema, indexes))
    assert (schema, indexes) == before


def test_sdk_reads_only_and_accepts_string_parameters(monkeypatch):
    """Validate a compatible collection with only metadata reads and no writes or embeddings."""
    schema, indexes = metadata()
    for field in schema["fields"]:
        field["params"] = {
            key: str(value).lower() for key, value in field.get("params", {}).items()
        }
    client = Mock()
    client.has_collection.return_value = True
    client.describe_collection.return_value = schema
    client.list_indexes.return_value = ["dense", "sparse"]
    client.describe_index.side_effect = indexes
    monkeypatch.setattr("ai_services.storage.milvus.MilvusClient", Mock(return_value=client))
    connection = MilvusConnection(MilvusSettings(uri="https://example.test", token="private-key"))
    try:
        service = IngestionPreflight({"OPENAI_API_KEY": "private-key"}, connection)
        result = service.require_ready()
        assert result["dimension"] == 1536
        assert result["readOnly"] is True
        assert result["openaiCredentialCheck"] == "presence_only"
        assert [call[0] for call in client.method_calls] == [
            "has_collection",
            "describe_collection",
            "list_indexes",
            "describe_index",
            "describe_index",
        ]
    finally:
        connection.close()


def test_missing_collection_is_reported_without_creating(monkeypatch):
    """Keep an absent collection absent and report its exact name."""
    client = Mock()
    client.has_collection.return_value = False
    monkeypatch.setattr("ai_services.storage.milvus.MilvusClient", Mock(return_value=client))
    connection = MilvusConnection(MilvusSettings(uri="https://example.test", token="private-key"))
    with pytest.raises(MilvusSchemaMismatch, match="meeting_transcript_chunks.*missing"):
        connection.validate_collection()
    assert [call[0] for call in client.method_calls] == ["has_collection"]
    connection.close()


def test_provider_errors_are_sanitized(monkeypatch, caplog):
    """Discard sensitive SDK error details from the public exception and application log."""
    client = Mock()
    client.has_collection.side_effect = MilvusException(message="private-key")
    monkeypatch.setattr("ai_services.storage.milvus.MilvusClient", Mock(return_value=client))
    connection = MilvusConnection(MilvusSettings(uri="https://example.test", token="private-key"))
    with pytest.raises(IngestionNotReady) as result:
        IngestionPreflight({"OPENAI_API_KEY": "private-key"}, connection).require_ready()
    assert "private-key" not in str(result.value) + caplog.text
    client.close.assert_called_once()
