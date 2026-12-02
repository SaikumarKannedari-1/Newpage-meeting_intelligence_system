"""Verify Zilliz configuration and client lifecycle with no cloud or model calls."""

import logging
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from ai_services.app import create_app
from ai_services.config.milvus import MilvusConfigurationError, MilvusSettings
from ai_services.storage import milvus
from ai_services.storage.milvus import MilvusConnection, MilvusUnavailableError, init_milvus


@pytest.fixture
def connection(monkeypatch):
    """Provide a lazy connection backed by a mock SDK and explicitly release it after each test."""
    client = Mock()
    client.list_collections.return_value = []
    client.has_collection.return_value = False
    factory = Mock(return_value=client)
    monkeypatch.setattr(milvus, "MilvusClient", factory)
    service = MilvusConnection(
        MilvusSettings(
            uri="https://cluster.example.test:19530",
            token="private-test-token",
            timeout=4,
        )
    )
    yield service, factory, client
    service.close()


def test_lazy_client_and_concurrent_reuse(connection):
    """Open no connection until requested and share one client across simultaneous callers."""
    service, factory, client = connection
    factory.assert_not_called()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(service.get_client) for _ in range(4)]
        results = [future.result() for future in futures]
    assert results == [client] * 4
    factory.assert_called_once_with(
        uri="https://cluster.example.test:19530",
        token="private-test-token",
        db_name="default",
        timeout=4,
    )


def test_check_is_read_only_and_accepts_empty_cluster(connection):
    """Verify a valid connection with zero collections using only a bounded metadata read."""
    service, _, client = connection
    assert service.check() == 0
    client.list_collections.assert_called_once_with(timeout=4)
    assert [call[0] for call in client.method_calls] == ["list_collections"]


def test_close_is_idempotent_and_reconnects(connection):
    """Release a cached connection exactly once and recreate it when explicitly requested again."""
    service, factory, client = connection
    service.get_client()
    service.close()
    service.close()
    client.close.assert_called_once()
    assert service.get_client() is client
    assert factory.call_count == 2


@pytest.mark.parametrize(
    "uri, token", [("", ""), ("https://cluster.example.test", ""), ("", "token")]
)
def test_missing_settings_do_not_open_sockets(monkeypatch, uri, token):
    """Require both the endpoint and token before invoking the SDK."""
    factory = Mock()
    monkeypatch.setattr(milvus, "MilvusClient", factory)
    service = MilvusConnection(MilvusSettings(uri=uri, token=token))
    with pytest.raises(MilvusConfigurationError, match="MILVUS_URI and MILVUS_TOKEN"):
        service.check()
    factory.assert_not_called()


@pytest.mark.parametrize("value", [0, -1, "bad", "nan", 61])
def test_invalid_timeout_is_safe(value):
    """Reject invalid timeouts without accepting zero or an unbounded cloud operation."""
    with pytest.raises(MilvusConfigurationError, match="MILVUS_TIMEOUT"):
        MilvusSettings.from_config({"MILVUS_TIMEOUT": value})


@pytest.mark.parametrize(
    "uri",
    [
        "http://cluster.example.test",
        "./local.db",
        "https://user:secret@cluster.example.test",
        "https://cluster.example.test?token=secret",
        "https://cluster.example.test/path",
        "https://cluster.example.test:99999",
        "https://",
    ],
)
def test_cloud_endpoint_validation_does_not_leak_input(uri):
    """Require a cloud TLS endpoint and keep credentials out of configuration exceptions."""
    with pytest.raises(MilvusConfigurationError) as result:
        MilvusSettings.from_config({"MILVUS_URI": uri, "MILVUS_TOKEN": "private-test-token"})
    assert "MILVUS_URI" in str(result.value)
    assert uri not in str(result.value)
    assert "private-test-token" not in str(result.value)


def test_connection_failure_is_sanitized_and_retryable(connection, caplog):
    """Hide provider exceptions while allowing a fresh attempt after failed initialization."""
    service, factory, _ = connection
    factory.side_effect = RuntimeError("private-test-token endpoint=private-host")
    with pytest.raises(MilvusUnavailableError) as result:
        service.get_client()
    assert "private-test-token" not in str(result.value) + caplog.text
    assert "private-host" not in str(result.value) + caplog.text
    factory.side_effect = None
    service.get_client()
    assert factory.call_count == 2


def test_failed_read_closes_stale_client_and_allows_retry(connection, caplog):
    """Reset a failed metadata connection without logging token-bearing SDK details."""
    service, factory, client = connection
    client.list_collections.side_effect = RuntimeError("private-test-token")
    with pytest.raises(MilvusUnavailableError):
        service.check()
    client.close.assert_called_once()
    assert "private-test-token" not in caplog.text
    client.list_collections.side_effect = None
    assert service.check() == 0
    assert factory.call_count == 2


def test_cleanup_failure_does_not_mask_original_error(connection, caplog):
    """Clear the cached reference even if the SDK cannot cleanly close its channel."""
    service, _, client = connection
    service.get_client()
    client.close.side_effect = RuntimeError("private-test-token")
    service.close()
    service.close()
    client.close.assert_called_once()
    assert "private-test-token" not in caplog.text


def test_settings_defaults_and_secret_representation():
    """Keep credentials and endpoint values out of settings representations while accepting defaults."""
    settings = MilvusSettings.from_config(
        {"MILVUS_TOKEN": " private-test-token ", "MILVUS_TIMEOUT": ""}
    )
    assert settings.db_name == "default"
    assert settings.timeout == 10
    assert settings.token.get_secret_value() == "private-test-token"
    assert "private-test-token" not in repr(settings)


def test_cli_check_and_sqlite_routes_remain_independent(app, connection):
    """Avoid network during HTTP requests and close the CLI's client after a read-only check."""
    service, factory, client = connection
    app.config.update(
        MILVUS_URI=service.settings.uri,
        MILVUS_TOKEN=service.settings.token.get_secret_value(),
        MILVUS_TIMEOUT=4,
    )
    init_milvus(app)
    assert app.test_client().get("/api/conversations").status_code == 200
    factory.assert_not_called()
    result = app.test_cli_runner().invoke(args=["check-milvus"])
    assert result.exit_code == 0
    assert "Zilliz connection OK: database=default, collections=0" in result.output
    client.close.assert_called_once()


def test_cli_missing_settings_exits_nonzero_without_network(app, monkeypatch):
    """Give a useful configuration error while leaving SQLite-only startup and routes usable."""
    factory = Mock()
    monkeypatch.setattr(milvus, "MilvusClient", factory)
    app.config.update(MILVUS_URI="", MILVUS_TOKEN="")
    init_milvus(app)
    result = app.test_cli_runner().invoke(args=["check-milvus"])
    assert result.exit_code == 1
    assert "Set MILVUS_URI and MILVUS_TOKEN" in result.output
    factory.assert_not_called()


def test_cli_cloud_failure_is_safe_and_exits_nonzero(app, connection):
    """Report unavailable Zilliz service without exposing provider exception messages."""
    service, factory, _ = connection
    app.config.update(
        MILVUS_URI=service.settings.uri, MILVUS_TOKEN=service.settings.token.get_secret_value()
    )
    init_milvus(app)
    factory.side_effect = RuntimeError("private-test-token")
    result = app.test_cli_runner().invoke(args=["check-milvus"])
    assert result.exit_code == 1
    assert "Could not connect to Zilliz" in result.output
    assert "private-test-token" not in result.output


@pytest.mark.parametrize("failure", [None, "connect", "read"])
def test_startup_logs_real_check_status_and_continues_on_failure(
    tmp_path, connection, caplog, failure
):
    """Verify startup checks read access, reports its result, and keeps routes usable on cloud failure."""
    service, factory, client = connection
    if failure == "connect":
        factory.side_effect = RuntimeError("private-test-token")
    elif failure == "read":
        client.list_collections.side_effect = RuntimeError("private-test-token")
    with caplog.at_level(logging.INFO, logger="ai_services"):
        application = create_app(
            {
                "DATABASE_URL": f"sqlite:///{tmp_path / 'startup.sqlite3'}",
                "MILVUS_URI": service.settings.uri,
                "MILVUS_TOKEN": service.settings.token.get_secret_value(),
                "MILVUS_TIMEOUT": 4,
                "MILVUS_CHECK_ON_STARTUP": True,
            }
        )
        try:
            assert application.test_client().get("/api/conversations").status_code == 200
            factory.assert_called_once()
            if failure:
                assert "Milvus startup check: UNAVAILABLE" in caplog.text
                assert "API startup will continue" in caplog.text
            else:
                assert "Milvus startup check: CONNECTED collections=0" in caplog.text
                client.list_collections.assert_called_once_with(timeout=4)
            assert "private-test-token" not in caplog.text
        finally:
            application.extensions["milvus"].close()
            application.extensions["conversation_store"].engine.dispose()


@pytest.mark.parametrize(
    "testing, enabled, expected", [(False, True, True), (False, False, False), (True, True, False)]
)
def test_startup_missing_configuration_and_opt_out(
    tmp_path, monkeypatch, caplog, testing, enabled, expected
):
    """Log missing credentials honestly and avoid SDK calls for missing settings, tests, or opt-out."""
    factory = Mock()
    monkeypatch.setattr(milvus, "MilvusClient", factory)
    application = create_app(
        {
            "TESTING": testing,
            "DATABASE_URL": f"sqlite:///{tmp_path / 'unconfigured.sqlite3'}",
            "MILVUS_URI": "",
            "MILVUS_TOKEN": "",
            "MILVUS_CHECK_ON_STARTUP": enabled,
        }
    )
    try:
        assert ("Milvus startup check: NOT CONFIGURED" in caplog.text) is expected
        factory.assert_not_called()
    finally:
        application.extensions["conversation_store"].engine.dispose()
