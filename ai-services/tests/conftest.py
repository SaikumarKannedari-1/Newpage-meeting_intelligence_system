"""Provide an isolated database and forbid external network use during API tests."""

import socket

import pytest

from ai_services.app import create_app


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
