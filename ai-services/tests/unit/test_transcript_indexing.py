"""Exercise batched indexing, exact readback and stable-ID recovery using isolated provider doubles."""

from dataclasses import replace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pymilvus import MilvusException

from ai_services.config.indexing import IndexingSettings
from ai_services.config.milvus_validation import MilvusSchemaMismatch
from ai_services.ingestion.chunking import prepare_chunks
from ai_services.ingestion.embeddings import EmbeddingError
from ai_services.ingestion.indexing import MeetingUnavailableError, TranscriptIndexer
from ai_services.ingestion.tokenizer import load_tokenizer
from ai_services.ingestion.transcripts import parse_turns
from ai_services.storage.transcript_chunks import ChunkStorageError
from tests.fakes_indexing import FakeEmbedder, FakeMilvus
from tests.unit.test_section_chunking import IdentityMasker


def prepared(count=5):
    """Create real section-aware chunks under canonical server-generated scope identifiers."""
    meeting, tenant, session = str(uuid4()), str(uuid4()), str(uuid4())
    text = "\n".join(
        f"## Topic {index}\n[00:01] Isha: Review synthetic item {index}." for index in range(count)
    )
    return prepare_chunks(
        parse_turns(text, meeting, "synthetic.txt"),
        meeting_id=meeting,
        tenantid=tenant,
        sessionid=session,
        source_filename="synthetic.txt",
        masker=IdentityMasker(),
        encoding=load_tokenizer(),
    )


def service():
    """Build the real coordinator with small batches, bounded retries and offline provider adapters."""
    milvus, embedder = FakeMilvus(), FakeEmbedder()
    indexer = TranscriptIndexer(
        {
            "OPENAI_API_KEY": "test-only-key",
            "EMBEDDING_BATCH_SIZE": 2,
            "MILVUS_VERIFY_ATTEMPTS": 3,
            "MILVUS_VERIFY_INTERVAL": 0,
        },
        milvus,
        embedder=embedder,
    )
    return indexer, milvus, embedder


def test_batches_store_exact_text_compact_metadata_and_verify_every_id():
    """Use the same text for dense/BM25 input, omit sparse vectors and preserve source references."""
    chunks = prepared()
    indexer, milvus, embedder = service()
    result = indexer.index(chunks, ensure_active=Mock())
    assert result.verified
    assert result.chunk_ids == tuple(chunk.chunk_id for chunk in chunks)
    assert [len(texts) for texts in embedder.calls] == [2, 2, 1]
    assert milvus.schema_checks == [1536]
    assert [text for batch in embedder.calls for text in batch] == [
        chunk.chunk_text for chunk in chunks
    ]
    assert set(milvus.client.records) == set(result.chunk_ids)
    for chunk in chunks:
        record = milvus.client.records[chunk.chunk_id]
        assert set(record) == {
            "chunk_id",
            "tenantid",
            "sessionid",
            "meeting_id",
            "chunk_index",
            "chunk_text",
            "dense_vector",
            "meta_data",
        }
        assert record["chunk_text"] == chunk.chunk_text
        assert len(record["dense_vector"]) == 1536
        assert record["meta_data"]["embedding_model"] == "text-embedding-3-small"
        assert "text" not in record["meta_data"]["fragments"][0]
        assert "text" in chunk.meta_data["fragments"][0]
    for query in milvus.client.queries:
        assert query["consistency_level"] == "Strong"
        assert query["limit"] <= 2
        assert all(
            getattr(chunks[0], key) in query["filter"]
            for key in ("tenantid", "sessionid", "meeting_id")
        )


@pytest.mark.parametrize("failure", ["embedding", "partial_write"])
def test_failure_then_explicit_retry_reuses_ids_without_duplicate_chunks(failure, caplog):
    """Recover a failed batch after already committed writes by replaying the same immutable chunks."""
    chunks = prepared()
    indexer, milvus, embedder = service()
    if failure == "embedding":
        embedder.fail_on_call = 2
        expected = EmbeddingError
    else:
        milvus.client.fail_on_write = 2
        expected = ChunkStorageError
    with pytest.raises(expected):
        indexer.index(chunks, ensure_active=Mock())
    committed = set(milvus.client.records)
    assert committed
    assert not milvus.client.queries
    assert "private-provider-details" not in caplog.text
    result = indexer.index(chunks, ensure_active=Mock())
    assert committed.issubset(result.chunk_ids)
    assert len(milvus.client.records) == len(chunks)
    assert set(milvus.client.records) == {chunk.chunk_id for chunk in chunks}


@pytest.mark.parametrize(
    "corruption",
    [
        "tenantid",
        "sessionid",
        "meeting_id",
        "chunk_text",
        "chunk_index",
        "metadata",
        "same_count_wrong_id",
        "duplicate",
    ],
)
def test_matching_count_does_not_replace_exact_scoped_verification(corruption):
    """Reject wrong records even when the returned number of rows equals the expected count."""
    indexer, milvus, _ = service()
    milvus.client.corruption = corruption
    with pytest.raises(ChunkStorageError):
        indexer.index(prepared(2), ensure_active=Mock())


def test_visibility_retries_are_bounded_and_require_real_readback(monkeypatch):
    """Wait only for missing IDs, then either confirm real rows or fail after the configured bound."""
    delay = Mock()
    monkeypatch.setattr("ai_services.storage.transcript_chunks.sleep", delay)
    indexer, milvus, _ = service()
    milvus.client.hidden_reads = 2
    assert indexer.index(prepared(1), ensure_active=Mock()).verified
    assert len(milvus.client.queries) == 3
    assert delay.call_count == 2
    indexer, milvus, _ = service()
    milvus.client.hidden_reads = 100
    with pytest.raises(ChunkStorageError, match="timed out"):
        indexer.index(prepared(1), ensure_active=Mock())
    assert len(milvus.client.queries) == 3


@pytest.mark.parametrize("mutation", ["scope", "id", "model", "index", "text"])
def test_invalid_prepared_data_never_reaches_providers(mutation):
    """Validate immutable identities, scope, model and text budget before network activity."""
    chunks = prepared(2)
    if mutation == "scope":
        chunks[1] = replace(chunks[1], sessionid=str(uuid4()))
    elif mutation == "id":
        chunks[0] = replace(chunks[0], chunk_id="a" * 64)
    elif mutation == "model":
        chunks[0] = replace(
            chunks[0], meta_data={**chunks[0].meta_data, "embedding_model": "wrong"}
        )
    elif mutation == "index":
        chunks[0] = replace(chunks[0], chunk_index=1)
    else:
        chunks[0] = replace(chunks[0], chunk_text="word " * 500)
    indexer, milvus, embedder = service()
    with pytest.raises(ValueError):
        indexer.index(chunks, ensure_active=Mock())
    assert not embedder.calls
    assert not milvus.schema_checks
    assert not milvus.client.writes


def test_schema_mismatch_and_inactive_meeting_prevent_embedding():
    """Revalidate the collection and meeting activity before spending tokens or writing vectors."""
    indexer, milvus, embedder = service()
    milvus.validate_collection = Mock(
        side_effect=MilvusSchemaMismatch(["dense_vector.dim mismatch"])
    )
    with pytest.raises(MilvusSchemaMismatch):
        indexer.index(prepared(1), ensure_active=Mock())
    assert not embedder.calls
    with pytest.raises(MeetingUnavailableError):
        indexer.index(
            prepared(1), ensure_active=Mock(side_effect=MeetingUnavailableError("inactive"))
        )
    assert not milvus.client.writes


def test_verification_provider_failure_is_not_reported_as_success(caplog):
    """Reject an unreadable collection after acknowledged writes without leaking SDK exceptions."""
    indexer, milvus, _ = service()
    milvus.client.query = Mock(side_effect=MilvusException(message="private-provider-details"))
    with pytest.raises(ChunkStorageError, match="Could not verify") as result:
        indexer.index(prepared(1), ensure_active=Mock())
    assert milvus.closes == 1
    assert "private-provider-details" not in str(result.value) + caplog.text


@pytest.mark.parametrize(
    "config",
    [
        {"EMBEDDING_BATCH_SIZE": 0},
        {"EMBEDDING_BATCH_SIZE": 65},
        {"OPENAI_EMBEDDING_TIMEOUT": "private-value"},
        {"MILVUS_VERIFY_ATTEMPTS": 11},
        {"MILVUS_VERIFY_INTERVAL": -1},
        {"MILVUS_VERIFY_INTERVAL": "nan"},
    ],
)
def test_indexing_settings_are_bounded_and_safe(config):
    """Reject unsafe limits without reflecting raw configuration in diagnostics."""
    with pytest.raises(ValueError) as result:
        IndexingSettings.from_config(config)
    assert "private-value" not in str(result.value)
