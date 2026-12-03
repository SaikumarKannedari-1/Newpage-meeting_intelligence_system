"""Provide an isolated database and forbid external network use during API tests."""

import socket

import pytest

from ai_services.app import create_app
from tests.fakes import ReadyPreflight


@pytest.fixture(autouse=True)
def offline_langfuse(monkeypatch):
    """Keep generic tests independent of developer telemetry credentials; dedicated tests inject their own SDK."""
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")


@pytest.fixture(autouse=True)
def guardrails_off(monkeypatch):
    """Keep tests independent of GUARDRAILS_MODE in a developer's .env, which create_app loads.

    Without this, enabling guardrails locally would make every Q&A test build a real engine.
    Dedicated tests turn guardrails on explicitly through the app config or their own environment.
    """
    monkeypatch.setenv("GUARDRAILS_MODE", "off")


@pytest.fixture(autouse=True)
def offline_preflight(monkeypatch):
    """Inject provider checks for existing route tests; preflight tests instantiate the real service."""

    def build_fake(config, milvus):
        """Supply a test-owned dependency adapter without production environment switches."""
        return ReadyPreflight()

    monkeypatch.setattr("ai_services.app.build_ingestion_preflight", build_fake)


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Create a test application whose database cannot affect local meeting data."""

    def reject_connection(*args, **kwargs):
        """Reject any accidental provider or external service connection."""
        raise AssertionError("API tests must not make network or LLM calls")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    application = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{tmp_path / 'conversations.sqlite3'}",
        }
    )
    yield application
    application.extensions["conversation_store"].engine.dispose()


@pytest.fixture
def client(app):
    """Expose Flask's HTTP test client with request contexts handled automatically."""
    return app.test_client()
