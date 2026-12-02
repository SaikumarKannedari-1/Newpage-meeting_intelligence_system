"""Validate exact OpenAI request text and one correctly mapped finite embedding per chunk offline."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ai_services.config.embeddings import EmbeddingSettings
from ai_services.ingestion.embeddings import (
    EmbeddingError,
    OpenAIEmbedder,
    provider_failure,
    validate_vectors,
)


@pytest.mark.parametrize(
    "status,code,expected",
    [
        (401, "invalid_api_key", "authentication failed (401)"),
        (403, "insufficient_permissions", "embedding access (403)"),
        (401, "ip_not_authorized", "IP address"),
        (403, "unsupported_country_region_territory", "country or region"),
        (404, "model_not_found", "model is unavailable"),
        (429, "insufficient_quota", "quota limit"),
    ],
)
def test_provider_failures_distinguish_credentials_permissions_and_policy(status, code, expected):
    """Explain actual provider categories without leaking messages containing keys or transcript data."""
    error = RuntimeError("private-key private-transcript")
    error.status_code = status
    error.code = code
    actual_code, message = provider_failure(error)
    assert actual_code == code
    assert expected in message
    assert "private-" not in message


def test_unknown_provider_code_is_never_echoed():
    """Discard arbitrary API payload codes and messages rather than treating them as safe logging fields."""
    error = RuntimeError("private-message")
    error.status_code = 401
    error.body = {"error": {"code": "private-key", "message": "private-message"}}
    code, message = provider_failure(error)
    assert code == "unknown"
    assert "private-" not in message


def response(indices=(0, 1), *, dimension=1536, model="text-embedding-3-small"):
    """Build SDK-shaped data whose vector values identify their originating input position."""
    return SimpleNamespace(
        model=model,
        data=[
            SimpleNamespace(index=index, embedding=[index + 0.1] * dimension) for index in indices
        ],
    )


def embedder_with(result):
    """Inject a synthetic OpenAI client while preserving real response validation."""
    client = Mock()
    client.embeddings.create.return_value = result
    return OpenAIEmbedder(
        EmbeddingSettings.from_config({"OPENAI_API_KEY": "test-only-key"}), client=client
    ), client


def test_exact_text_default_dimension_and_out_of_order_response():
    """Preserve input text, omit dimension overrides, and map out-of-order response indices correctly."""
    embedder, client = embedder_with(response((1, 0)))
    texts = [
        "Section: QA\nL008 [14:09] Speaker 1: Send the plan.",
        "Section: Actions\nLiteral <|endoftext|>.",
    ]
    vectors = embedder.embed(texts)
    client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small", input=texts, encoding_format="float"
    )
    assert vectors[0][0] == 0.1
    assert vectors[1][0] == 1.1


@pytest.mark.parametrize(
    "result",
    [
        response((0,)),
        response((0, 0)),
        response((0, 2)),
        response((0, -1)),
        response((0, True)),
        response(dimension=3072),
        response(model="another-model"),
        SimpleNamespace(model="text-embedding-3-small", data=None),
        SimpleNamespace(model="text-embedding-3-small", data=[None, None]),
    ],
)
def test_invalid_provider_responses_are_rejected(result):
    """Reject missing, duplicated, out-of-range or malformed vectors and model mismatches."""
    embedder, _ = embedder_with(result)
    with pytest.raises(EmbeddingError):
        embedder.embed(["First protected turn", "Second protected turn"])


@pytest.mark.parametrize(
    "vectors,count",
    [
        ([], 1),
        ([[0.1] * 1535], 1),
        ([[float("nan")] * 1536], 1),
        ([[float("inf")] * 1536], 1),
        ([[True] * 1536], 1),
        ([["private-value"] * 1536], 1),
        ([[0.0] * 1536], 1),
    ],
)
def test_vector_validation_rejects_invalid_numeric_values(vectors, count):
    """Require finite nonzero vectors without echoing response values in error messages."""
    with pytest.raises(EmbeddingError) as result:
        validate_vectors(vectors, count)
    assert "private-value" not in str(result.value)


def test_provider_errors_hide_transcript_and_secret_details(caplog):
    """Sanitize provider exceptions before they become job/CLI errors or application logs."""
    embedder, client = embedder_with(response())
    client.embeddings.create.side_effect = RuntimeError("private-key private-transcript")
    with pytest.raises(EmbeddingError) as result:
        embedder.embed(["Protected text"])
    assert "private-key" not in str(result.value) + caplog.text
    assert "private-transcript" not in str(result.value) + caplog.text


def test_client_uses_bounded_timeout_and_explicit_retries(monkeypatch):
    """Construct no real sockets and make client cleanup and retry settings explicit."""
    factory = Mock()
    monkeypatch.setattr("ai_services.ingestion.embeddings.OpenAI", factory)
    embedder = OpenAIEmbedder(
        EmbeddingSettings.from_config({"OPENAI_API_KEY": "test-only-key"}), timeout=12
    )
    factory.assert_called_once_with(api_key="test-only-key", timeout=12, max_retries=0)
    embedder.close()
    factory.return_value.close.assert_called_once()


def test_embedding_request_accepts_remaining_qa_timeout():
    """Forward a request-specific deadline cap without altering normal ingestion defaults."""
    embedder, client = embedder_with(response((0,)))
    embedder.embed(["Protected question"], timeout=2.5)
    client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small",
        input=["Protected question"],
        encoding_format="float",
        timeout=2.5,
    )


def test_client_setup_and_cleanup_errors_do_not_expose_provider_details(monkeypatch, caplog):
    """Sanitize client construction and prevent cleanup errors from replacing a useful job failure."""
    monkeypatch.setattr(
        "ai_services.ingestion.embeddings.OpenAI", Mock(side_effect=RuntimeError("private-key"))
    )
    with pytest.raises(EmbeddingError) as result:
        OpenAIEmbedder(EmbeddingSettings.from_config({"OPENAI_API_KEY": "test-only-key"}))
    assert "private-key" not in str(result.value) + caplog.text
    embedder, client = embedder_with(response())
    client.close.side_effect = OSError("private-key")
    embedder.close()
    assert "private-key" not in caplog.text


def embedding_response(**extra):
    """Build a minimal SDK-shaped embedding response for one input."""
    return SimpleNamespace(
        model="text-embedding-3-small",
        data=[SimpleNamespace(index=0, embedding=[0.1] * 1536)],
        **extra,
    )


def test_embedding_log_reports_tokens_and_latency_without_text(caplog):
    """Make embedding cost visible while keeping the embedded text out of logs."""
    client = Mock()
    client.embeddings.create.return_value = embedding_response(
        usage=SimpleNamespace(total_tokens=7)
    )
    embedder = OpenAIEmbedder(EmbeddingSettings(api_key="k"), client=client)
    with caplog.at_level(logging.INFO, logger="ai_services.ingestion.embeddings"):
        embedder.embed(["private transcript text"])
    assert "tokens=7 latency_ms=" in caplog.text and "private transcript" not in caplog.text


def test_embedding_log_reports_unknown_tokens_for_missing_or_malformed_usage(caplog):
    """Never fail or log doubles when the provider omits usage metadata."""
    for usage in (
        None,
        SimpleNamespace(total_tokens=True),
        SimpleNamespace(total_tokens=-1),
        Mock(),
    ):
        client = Mock()
        client.embeddings.create.return_value = embedding_response(usage=usage)
        embedder = OpenAIEmbedder(EmbeddingSettings(api_key="k"), client=client)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="ai_services.ingestion.embeddings"):
            embedder.embed(["text"])
        assert "tokens=- latency_ms=" in caplog.text


def test_embedding_provider_failure_is_tagged_with_a_reason():
    """Let the request-failure log name the provider cause without reflecting its message."""
    error = RuntimeError("private-key private-transcript")
    error.status_code, error.code = 401, "invalid_api_key"
    client = Mock()
    client.embeddings.create.side_effect = error
    embedder = OpenAIEmbedder(EmbeddingSettings(api_key="k"), client=client)
    with pytest.raises(EmbeddingError) as failure:
        embedder.embed(["text"])
    assert failure.value.reason == "embedding_provider_invalid_api_key"
