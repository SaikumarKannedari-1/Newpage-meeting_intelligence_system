"""Verify optional Langfuse connectivity, secret-safe diagnostics and bounded process cleanup offline."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

from ai_services.config.langfuse import LangfuseConfigurationError, LangfuseSettings
from ai_services.observability import langfuse as telemetry

CONFIG = {
    "LANGFUSE_ENABLED": "true",
    "LANGFUSE_PUBLIC_KEY": "private-public-key",
    "LANGFUSE_SECRET_KEY": "private-secret-key",
    "LANGFUSE_BASE_URL": "https://langfuse.example.test",
}


def settings(**changes):
    """Create synthetic settings without consulting the developer's environment or API credentials."""
    return LangfuseSettings.from_config({**CONFIG, **changes})


def connection_with(backend=None, **changes):
    """Inject a synchronous SDK boundary with no sockets, exporter threads or implicit tracing."""
    backend = backend if backend is not None else Mock()
    backend.check.return_value = True
    factory = Mock(return_value=backend)
    return (
        telemetry.LangfuseConnection(settings(**changes), backend_factory=factory),
        backend,
        factory,
    )


@pytest.mark.parametrize("enabled", [None, "false", "0", False, "off", "no"])
def test_disabled_mode_ignores_unused_credentials_and_makes_no_clients(enabled, caplog):
    """Allow application startup with empty or unused invalid values while telemetry is disabled."""
    config = LangfuseSettings.from_config(
        {"LANGFUSE_ENABLED": enabled, "LANGFUSE_BASE_URL": "private-invalid-url"}
    )
    factory = Mock(side_effect=AssertionError("Disabled mode must not create clients"))
    connection = telemetry.LangfuseConnection(config, backend_factory=factory)
    with caplog.at_level(logging.INFO, logger="ai_services"):
        assert connection.start() == "DISABLED"
    assert connection.get_client() is None
    factory.assert_not_called()
    assert "Langfuse startup check: DISABLED" in caplog.text
    connection.close()


@pytest.mark.parametrize(
    "change,field",
    [
        ({"LANGFUSE_ENABLED": "invalid"}, "LANGFUSE_ENABLED"),
        ({"LANGFUSE_PUBLIC_KEY": ""}, "LANGFUSE_PUBLIC_KEY"),
        ({"LANGFUSE_SECRET_KEY": ""}, "LANGFUSE_SECRET_KEY"),
        ({"LANGFUSE_BASE_URL": ""}, "LANGFUSE_BASE_URL"),
        ({"LANGFUSE_BASE_URL": "ftp://private-host"}, "LANGFUSE_BASE_URL"),
        ({"LANGFUSE_BASE_URL": "https://private-key@host.test"}, "LANGFUSE_BASE_URL"),
        ({"LANGFUSE_BASE_URL": "https://host.test?token=private-key"}, "LANGFUSE_BASE_URL"),
        ({"LANGFUSE_BASE_URL": "https://host.test/#private-key"}, "LANGFUSE_BASE_URL"),
        ({"LANGFUSE_BASE_URL": "https://host.test:99999"}, "LANGFUSE_BASE_URL"),
        ({"LANGFUSE_TRACING_ENVIRONMENT": "private/branch"}, "LANGFUSE_TRACING_ENVIRONMENT"),
        ({"LANGFUSE_TIMEOUT": 0}, "LANGFUSE_TIMEOUT"),
        ({"LANGFUSE_TIMEOUT": "nan"}, "LANGFUSE_TIMEOUT"),
        ({"LANGFUSE_SHUTDOWN_TIMEOUT": 11}, "LANGFUSE_SHUTDOWN_TIMEOUT"),
    ],
)
def test_invalid_settings_report_only_safe_field_names(change, field):
    """Never echo invalid values, keys or endpoint query strings in configuration diagnostics."""
    with pytest.raises(LangfuseConfigurationError) as failure:
        settings(**change)
    assert field in failure.value.fields
    assert "private" not in str(failure.value)


def test_valid_self_hosted_settings_and_secret_representation():
    """Support a self-hosted URL prefix and environment-style numeric values without exposing keys."""
    configured = settings(
        LANGFUSE_BASE_URL="http://localhost:3000/langfuse/",
        LANGFUSE_TIMEOUT="1.5",
        LANGFUSE_SHUTDOWN_TIMEOUT="0.5",
    )
    assert configured.base_url == "http://localhost:3000/langfuse"
    assert configured.timeout == 1.5 and configured.shutdown_timeout == 0.5
    assert "private" not in repr(configured)


def test_success_is_checked_once_and_shutdown_is_idempotent(caplog):
    """Expose one healthy client and perform SDK shutdown/flush only once for repeated callers."""
    connection, backend, factory = connection_with()
    with caplog.at_level(logging.INFO, logger="ai_services"):
        assert connection.start() == "CONNECTED"
        assert connection.start() == "CONNECTED"
        assert connection.get_client() is backend.client
        connection.close()
        connection.close()
    factory.assert_called_once()
    backend.check.assert_called_once()
    backend.shutdown.assert_called_once()
    assert connection.get_client() is None
    assert "CONNECTED capture=metadata_only pipelines=qa,ingestion" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.parametrize("code", [401, 403, 500, None])
def test_sdk_failure_is_nonfatal_and_never_logs_exception_payload(code, caplog):
    """Convert authentication/network failures into safe unavailable status and close partial resources."""
    connection, backend, _ = connection_with()
    error = RuntimeError("private-secret-key private-project-response")
    error.status_code = code
    backend.check.side_effect = error
    assert connection.start() == "UNAVAILABLE"
    assert connection.get_client() is None
    backend.shutdown.assert_called_once()
    assert "UNAVAILABLE" in caplog.text and "private" not in caplog.text


def test_empty_project_response_is_not_reported_as_connected():
    """Require project-scoped authenticated access rather than merely reaching an HTTP endpoint."""
    connection, backend, _ = connection_with()
    backend.check.return_value = False
    assert connection.start() == "UNAVAILABLE"
    assert connection.get_client() is None


def test_constructor_failure_is_sanitized(caplog):
    """Keep API startup available even when SDK initialization raises before a client is usable."""
    factory = Mock(side_effect=RuntimeError("private-secret-key"))
    connection = telemetry.LangfuseConnection(settings(), backend_factory=factory)
    assert connection.start() == "UNAVAILABLE"
    assert "private" not in caplog.text
    connection.close()


def test_slow_shutdown_is_bounded_without_creating_threads_at_exit(caplog):
    """Stop waiting after the grace period while a daemon finishes SDK flush in the background."""
    release, entered = Event(), Event()
    connection, backend, _ = connection_with(LANGFUSE_SHUTDOWN_TIMEOUT=0.1)

    def slow_shutdown():
        """Hold only a synthetic shutdown path, then release it so the test leaves no waiting threads."""
        entered.set()
        release.wait(timeout=5)

    backend.shutdown.side_effect = slow_shutdown
    connection.start()
    worker = connection._shutdown_thread
    started = time.monotonic()
    try:
        connection.close()
        assert time.monotonic() - started < 1
        assert entered.is_set() and worker.daemon
        assert "shutdown: TIMEOUT" in caplog.text
    finally:
        release.set()
        worker.join(timeout=1)


def test_shutdown_error_does_not_escape_or_leak(caplog):
    """Do not let SDK shutdown failures replace an application result or expose raw exceptions."""
    connection, backend, _ = connection_with()
    backend.shutdown.side_effect = RuntimeError("private-secret-key")
    connection.start()
    connection.close()
    assert "shutdown: FAILED" in caplog.text and "private" not in caplog.text


def test_concurrent_start_creates_only_one_client():
    """Keep repeated app initialization from racing into duplicate SDK clients in a process."""
    connection, _, factory = connection_with()
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: connection.start(), range(12)))
        factory.assert_called_once()
        assert connection.status == "CONNECTED"
    finally:
        connection.close()


def test_process_registry_reuses_enabled_connection_and_rejects_reconfiguration(monkeypatch):
    """Keep one client owner per process; changed keys must not replace an active client's configuration."""
    monkeypatch.setattr(telemetry, "_process_connection", None)
    first = telemetry.process_connection(CONFIG)
    assert telemetry.process_connection(dict(CONFIG)) is first
    changed = telemetry.process_connection({**CONFIG, "LANGFUSE_SECRET_KEY": "private-other-key"})
    assert changed.start() == "UNAVAILABLE"
    assert changed.get_client() is None


@pytest.mark.parametrize("name", ["LANGFUSE_TRACING_ENABLED", "OTEL_SDK_DISABLED"])
def test_native_sdk_opt_out_is_respected(monkeypatch, name):
    """Do not claim readiness or construct a client when the SDK has been explicitly disabled."""
    monkeypatch.setenv(name, "false" if name == "LANGFUSE_TRACING_ENABLED" else "true")
    connection, _, factory = connection_with()
    assert connection.start() == "DISABLED"
    factory.assert_not_called()


def test_real_sdk_authentication_uses_mock_transport_and_never_exports_content():
    """Check SDK 5.3 compatibility, explicit retry limits and isolated tracing without real network calls."""
    from opentelemetry import trace

    seen = []
    global_provider = trace.get_tracer_provider()

    def handle(request):
        """Return a synthetic valid project response using the actual generated SDK response schema."""
        seen.append(request)
        assert request.method == "GET" and request.url.path == "/api/public/projects"
        assert request.content == b""
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "test-project",
                        "name": "Synthetic",
                        "metadata": {},
                        "organization": {"id": "test-organization", "name": "Synthetic"},
                    }
                ]
            },
        )

    configured = settings(
        LANGFUSE_PUBLIC_KEY="pk-lf-" + str(uuid4()), LANGFUSE_SECRET_KEY="sk-lf-synthetic"
    )
    backend = telemetry.LangfuseBackend(configured, transport=httpx.MockTransport(handle))
    try:
        assert backend.check() is True
        assert trace.get_tracer_provider() is global_provider
        with backend.client.start_as_current_observation(
            name="private-operation", input="private-transcript"
        ):
            pass
        assert len(seen) == 1
        assert telemetry.approved_span(SimpleNamespace()) is False
    finally:
        backend.shutdown()
    assert backend.http.is_closed
    assert len(seen) == 1
