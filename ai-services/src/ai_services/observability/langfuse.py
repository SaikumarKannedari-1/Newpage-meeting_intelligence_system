"""Own optional process-local Langfuse connectivity with safe logs and bounded shutdown."""

import atexit
import base64
import logging
import os
from threading import Event, RLock, Thread

import click

from ai_services.config.langfuse import LangfuseConfigurationError, LangfuseSettings
from ai_services.observability.qa_tracing import MetadataOnlyExporter, approved_span

logger = logging.getLogger(__name__)
_process_lock = RLock()
_process_connection = None


class LangfuseBackend:
    """Encapsulate the pinned SDK, isolated tracer provider and owned HTTP transport."""

    def __init__(self, settings: LangfuseSettings, *, transport=None):
        """Initialize an isolated provider with metadata-only, explicitly approved span exports."""
        import httpx
        from langfuse import Langfuse
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON

        self.settings = settings
        # SDK debug/startup/error messages may include keys or response bodies; use our safe diagnostics.
        logging.getLogger("langfuse").disabled = True
        self.http = httpx.Client(
            timeout=settings.timeout, follow_redirects=False, transport=transport
        )
        logging.getLogger("opentelemetry.exporter.otlp.proto.http.trace_exporter").disabled = True
        self.provider = TracerProvider(
            sampler=ALWAYS_ON,
            shutdown_on_exit=False,
            resource=Resource({"service.name": "meeting-intelligence-ai-services"}),
        )
        credentials = base64.b64encode(
            f"{settings.public_key.get_secret_value()}:{settings.secret_key.get_secret_value()}".encode()
        ).decode("ascii")
        exporter = MetadataOnlyExporter(
            OTLPSpanExporter(
                endpoint=settings.base_url.rstrip("/") + "/api/public/otel/v1/traces",
                headers={
                    "Authorization": "Basic " + credentials,
                    "x-langfuse-ingestion-version": "4",
                },
                timeout=settings.timeout,
            )
        )
        try:
            self.client = Langfuse(
                public_key=settings.public_key.get_secret_value(),
                secret_key=settings.secret_key.get_secret_value(),
                base_url=settings.base_url,
                environment=settings.environment,
                timeout=settings.timeout,
                httpx_client=self.http,
                debug=False,
                tracing_enabled=True,
                tracer_provider=self.provider,
                should_export_span=approved_span,
                span_exporter=exporter,
            )
        except Exception:
            self.http.close()
            self.provider.shutdown()
            raise

    def check(self) -> bool:
        """Use a read-only project-key check with SDK retries explicitly disabled."""
        response = self.client.api.projects.get(
            request_options={"timeout_in_seconds": self.settings.timeout, "max_retries": 0}
        )
        return isinstance(response.data, list) and bool(response.data)

    def shutdown(self) -> None:
        """Flush and close owned resources; the connection executes this on a prestarted daemon."""
        try:
            # SDK 5.3 unregisters its own atexit callback before the potentially blocking flush.
            self.client.shutdown()
        finally:
            try:
                self.provider.shutdown()
            finally:
                self.http.close()


class LangfuseConnection:
    """Keep SDK health optional and expose a client only after a successful startup check."""

    def __init__(
        self,
        settings: LangfuseSettings | None,
        *,
        configuration_error=None,
        backend_factory=None,
    ):
        """Prepare state without constructing SDK clients, starting threads or making network calls."""
        self.settings = settings
        self.configuration_error = configuration_error
        self.backend_factory = backend_factory or LangfuseBackend
        self.pid = os.getpid()
        self.status = "DISABLED"
        self._lock = RLock()
        self._started = False
        self._closed = False
        self._backend = None
        self._shutdown_requested = Event()
        self._shutdown_finished = Event()
        self._shutdown_thread = None

    def start(self) -> str:
        """Log and authenticate once, containing provider failures so API startup can continue."""
        with self._lock:
            if self._started or self._closed:
                return self.status
            self._started = True
            if self.configuration_error is not None:
                self.status = "UNAVAILABLE"
                logger.warning(
                    "Langfuse startup check: UNAVAILABLE reason=configuration fields=%s",
                    ",".join(self.configuration_error.fields),
                )
                return self.status
            if not self.settings.enabled:
                logger.info("Langfuse startup check: DISABLED")
                return self.status
            if (
                os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() == "false"
                or os.environ.get("OTEL_SDK_DISABLED", "false").lower() == "true"
            ):
                logger.info("Langfuse startup check: DISABLED reason=sdk_opt_out")
                return self.status
        logger.info("Langfuse startup check: CHECKING")
        try:
            self._backend = self.backend_factory(self.settings)
            # Starting this before interpreter shutdown avoids Python 3.12's atexit thread-creation ban.
            with self._lock:
                self._shutdown_thread = Thread(
                    target=self._shutdown_backend, name="langfuse-shutdown", daemon=True
                )
                self._shutdown_thread.start()
                if self._closed:
                    self._shutdown_requested.set()
                    return self.status
                atexit.register(self.close)
            if not self._backend.check():
                raise RuntimeError("Langfuse project-key check returned no project")
            with self._lock:
                if self._closed:
                    return self.status
                self.status = "CONNECTED"
            logger.info(
                "Langfuse startup check: CONNECTED capture=metadata_only pipelines=qa,ingestion"
            )
        except Exception as error:  # noqa: BLE001 - do not expose SDK exception strings, URLs or credentials.
            self.status = "UNAVAILABLE"
            status = getattr(error, "status_code", None)
            reason = "authentication" if status in (401, 403) else "connection_or_sdk"
            logger.warning(
                "Langfuse startup check: UNAVAILABLE reason=%s error_type=%s http_status=%s",
                reason,
                type(error).__name__,
                status if type(status) is int else "-",
            )
            self.close()
        return self.status

    def get_client(self):
        """Return only the healthy process-owned SDK client; disabled/unavailable telemetry is a no-op."""
        with self._lock:
            if self.pid != os.getpid() or self._closed or self.status != "CONNECTED":
                return None
            return self._backend.client

    def _shutdown_backend(self) -> None:
        """Wait for normal process/worker cleanup and contain SDK flush or transport errors."""
        self._shutdown_requested.wait()
        try:
            self._backend.shutdown()
        except Exception as error:  # noqa: BLE001 - a telemetry failure must not leak payloads or break shutdown.
            logger.warning("Langfuse shutdown: FAILED error_type=%s", type(error).__name__)
        finally:
            self._shutdown_finished.set()

    def close(self) -> None:
        """Wait at most the configured grace period; SDK shutdown includes flushing pending telemetry."""
        with self._lock:
            if self.pid != os.getpid() or self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            if self.status == "CONNECTED":
                self.status = "DISABLED"
            thread = self._shutdown_thread
        self._shutdown_requested.set()
        if thread is None:
            return
        if not self._shutdown_finished.wait(self.settings.shutdown_timeout):
            logger.warning("Langfuse shutdown: TIMEOUT pending_telemetry_may_be_lost=true")
        else:
            logger.info("Langfuse shutdown: COMPLETE")


def process_connection(config) -> LangfuseConnection:
    """Reuse one enabled client per process; configuration changes require restarting that process."""
    global _process_connection
    try:
        settings = LangfuseSettings.from_config(config)
    except LangfuseConfigurationError as error:
        return LangfuseConnection(None, configuration_error=error)
    if not settings.enabled:
        return LangfuseConnection(settings)
    with _process_lock:
        if _process_connection is not None and _process_connection.pid == os.getpid():
            if _process_connection.settings == settings:
                return _process_connection
            return LangfuseConnection(
                None,
                configuration_error=LangfuseConfigurationError(
                    ["restart_required_for_changed_configuration"]
                ),
            )
        _process_connection = LangfuseConnection(settings)
        return _process_connection


def init_langfuse(app) -> None:
    """Register process lifecycle and a read-only CLI check without instrumenting any application payloads."""
    # Test applications remain offline even when the developer has enabled Langfuse in their .env.
    connection = process_connection({"LANGFUSE_ENABLED": False} if app.testing else app.config)
    app.extensions["langfuse"] = connection
    connection.start()

    @app.cli.command("check-langfuse")
    def check_langfuse() -> None:
        """Check the configured project connection without generating traces or calling any model."""
        try:
            status = connection.start()
            if status == "UNAVAILABLE":
                raise click.ClickException(
                    "Langfuse is unavailable. Check the safe startup diagnostic and backend settings."
                )
            click.echo(f"Langfuse {status}. Q&A and ingestion capture are metadata-only.")
        finally:
            connection.close()
