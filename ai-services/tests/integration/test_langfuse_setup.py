"""Verify Flask registration and nonfatal telemetry startup with offline client doubles."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from ai_services.app import create_app
from ai_services.config.langfuse import LangfuseSettings
from ai_services.observability import langfuse as telemetry


@pytest.mark.parametrize("healthy", [True, False])
def test_langfuse_startup_does_not_control_flask_availability(
    tmp_path, monkeypatch, healthy, caplog
):
    """Log checking before the result and serve requests even when telemetry is unavailable."""
    backend = Mock()
    backend.check.return_value = healthy
    connection = telemetry.LangfuseConnection(
        LangfuseSettings.from_config(
            {
                "LANGFUSE_ENABLED": True,
                "LANGFUSE_PUBLIC_KEY": "test-public",
                "LANGFUSE_SECRET_KEY": "test-secret",
                "LANGFUSE_BASE_URL": "https://example.test",
            }
        ),
        backend_factory=Mock(return_value=backend),
    )
    monkeypatch.setattr(telemetry, "process_connection", lambda config: connection)
    app = create_app(
        {
            "TESTING": False,
            "DATABASE_URL": f"sqlite:///{tmp_path / 'test.sqlite3'}",
            "MILVUS_CHECK_ON_STARTUP": False,
        }
    )
    try:
        assert app.extensions["langfuse"] is connection
        assert connection.status == ("CONNECTED" if healthy else "UNAVAILABLE")
        checking = "Langfuse startup check: CHECKING"
        result_status = "Langfuse startup check: " + connection.status
        assert caplog.text.index(checking) < caplog.text.index(result_status)
        assert caplog.text.count(checking) == 1
        assert (
            app.test_client().post("/api/conversations", json={"title": "Synthetic"}).status_code
            == 201
        )
        result = app.test_cli_runner().invoke(args=["check-langfuse"])
        assert result.exit_code == (0 if healthy else 1)
        assert "test-secret" not in result.output and "test-public" not in result.output
    finally:
        connection.close()
        app.extensions["conversation_store"].engine.dispose()


def test_normal_test_app_stays_offline_even_with_developer_langfuse_env(tmp_path, monkeypatch):
    """Prevent generic API tests from constructing a real SDK client after local credentials are configured."""
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "private-local-key")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "private-local-secret")
    factory = Mock(side_effect=AssertionError("Test apps must not initialize external SDK clients"))
    monkeypatch.setattr(telemetry, "LangfuseBackend", factory)
    app = create_app({"TESTING": True, "DATABASE_URL": f"sqlite:///{tmp_path / 'offline.sqlite3'}"})
    try:
        assert app.extensions["langfuse"].status == "DISABLED"
        factory.assert_not_called()
        assert app.test_cli_runner().invoke(args=["check-langfuse"]).exit_code == 0
    finally:
        app.extensions["conversation_store"].engine.dispose()


def test_real_sdk_atexit_flush_cannot_block_process_exit():
    """Verify the pinned SDK removes its native exit hook before a simulated stuck flush waits forever."""
    source = '''"""Exercise SDK shutdown in a disposable process with synthetic credentials and no sockets."""
from threading import Event
import httpx
from ai_services.config.langfuse import LangfuseSettings
from ai_services.observability.langfuse import LangfuseBackend, LangfuseConnection

def handle(request):
    """Answer only the SDK's read-only project check using a mock transport."""
    assert request.method == "GET" and request.url.path == "/api/public/projects"
    return httpx.Response(200, json={"data": [{"id": "test-project", "name": "Synthetic", "metadata": {}, "organization": {"id": "test-org", "name": "Synthetic"}}]})

def stuck_flush():
    """Simulate a hung SDK flush without performing any provider export or network request."""
    Event().wait()

settings = LangfuseSettings.from_config({"LANGFUSE_ENABLED": True, "LANGFUSE_PUBLIC_KEY": "pk-lf-synthetic", "LANGFUSE_SECRET_KEY": "sk-lf-synthetic", "LANGFUSE_BASE_URL": "https://example.test", "LANGFUSE_SHUTDOWN_TIMEOUT": 0.1})
backend = LangfuseBackend(settings, transport=httpx.MockTransport(handle))
# Deliberately test the pinned SDK's internal atexit ordering, never used by production code.
backend.client._resources.flush = stuck_flush
connection = LangfuseConnection(settings, backend_factory=lambda configured: backend)
assert connection.start() == "CONNECTED"
'''
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("LANGFUSE_", "OTEL_"))
    }
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    result = subprocess.run(
        [sys.executable, "-c", source],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Langfuse shutdown: TIMEOUT" in result.stderr
