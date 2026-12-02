"""Exercise local PII protection and tokenizer setup without permitting network access."""

import socket
from unittest.mock import Mock

import pytest
import tiktoken

from ai_services.guardrails.privacy import PresidioMasker, PrivacyError, build_masker
from ai_services.ingestion.chunking import prepare_chunks, token_count
from ai_services.ingestion.tokenizer import load_tokenizer
from ai_services.ingestion.transcripts import parse_turns


@pytest.fixture(autouse=True)
def reject_network(monkeypatch):
    """Prove local language-model loading and text preparation need no network or provider keys."""

    def reject(*args, **kwargs):
        """Reject unexpected sockets, including automatic asset downloads."""
        raise AssertionError("Preparation must remain offline")

    monkeypatch.setattr(socket.socket, "connect", reject)


def test_presidio_masks_body_titles_and_filename_and_pseudonymizes_speakers():
    """Remove synthetic contact details from every external text/metadata field using the real local model."""
    protector = PresidioMasker()
    turns = parse_turns(
        "## Contact alice@example.com\n[00:01] Alice: Email alice@example.com or call 212-555-0198.",
        "m",
        "review.txt",
    )
    chunks = prepare_chunks(
        turns,
        meeting_id="m",
        tenantid="t",
        sessionid="s",
        source_filename="alice@example.com.txt",
        masker=protector,
        encoding=load_tokenizer(),
    )
    assert "alice@example.com" not in str(chunks)
    assert "212-555-0198" not in str(chunks)
    assert "<EMAIL_ADDRESS>" in chunks[0].chunk_text
    assert "Speaker 1" in chunks[0].chunk_text
    assert chunks[0].meta_data["fragments"][0]["line_start"] == 2
    assert turns[0]["speaker"] == "Alice"
    assert turns[0]["text"].startswith("Email alice@example.com")


def test_missing_model_and_masking_errors_fail_closed(monkeypatch):
    """Fail explicitly when local assets or analysis fail and never return unprotected input."""
    with pytest.raises(PrivacyError, match="Local PII model is unavailable"):
        PresidioMasker("missing_local_model")
    with pytest.raises(PrivacyError, match="PII_POLICY"):
        build_masker({"PII_POLICY": "off"})
    protector = PresidioMasker()
    monkeypatch.setattr(
        protector.analyzer, "analyze", Mock(side_effect=ValueError("private transcript"))
    )
    with pytest.raises(PrivacyError) as result:
        protector.mask("private transcript")
    assert "private transcript" not in str(result.value)


def test_embedding_tokenizer_and_missing_or_corrupt_assets(tmp_path):
    """Use the model's tokenizer mapping, treat special-token strings literally, and reject invalid assets."""
    encoding = load_tokenizer()
    assert tiktoken.model.encoding_name_for_model("text-embedding-3-small") == encoding.name
    for text in ["Meeting review.", "<|endoftext|>", "中文😀", " " * 1000]:
        assert token_count(text, encoding) > 0
        assert encoding.decode(encoding.encode_ordinary(text)) == text
    with pytest.raises(RuntimeError, match="prepare_tokenizer.py"):
        load_tokenizer(str(tmp_path / "missing"))
    invalid = tmp_path / "corrupt.tiktoken"
    invalid.write_text("invalid vocabulary")
    with pytest.raises(RuntimeError, match="prepare_tokenizer.py"):
        load_tokenizer(str(invalid))
