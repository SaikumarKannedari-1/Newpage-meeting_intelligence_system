"""ASGI entry point: ``uvicorn app.main:app`` serves the Flask API together with its ingestion worker.

The Flask application is synchronous (WSGI), so requests are bridged to ASGI with ``a2wsgi`` and run
on a thread pool. The ingestion worker, which indexes uploads in the background, is started and
stopped with the server's lifespan as a child process: the same isolated process, environment and
graceful SIGTERM shutdown that ``scripts/run_backend.py`` uses. Importing this module has no side
effects; the Flask app and the worker are created only when the server starts.
"""

import asyncio
import contextlib
import logging
import subprocess
import sys
import time
from collections.abc import Callable, Sequence

from a2wsgi import WSGIMiddleware

from ai_services.devserver import BACKEND_ROOT, child_environment
from ai_services.observability.diagnostics import log_failure

logger = logging.getLogger(__name__)

WORKER_COMMAND = (
    sys.executable,
    "-m",
    "flask",
    "--app",
    "ai_services.app:create_app",
    "ingestion-worker",
)
# Flask used to get a thread per request under Werkzeug; long Q&A calls plus status polling need room.
WSGI_THREADS = 32
# A worker that exits sooner than this after starting almost always lost the single-worker lock.
EARLY_EXIT_SECONDS = 30.0
DEFAULT_SHUTDOWN_SECONDS = 60.0
_DISABLED_VALUES = {"false", "0", "no", "off"}


class EmbeddedWorker:
    """Own the ingestion worker as a child process for the lifetime of the web server."""

    def __init__(
        self,
        command: Sequence[str] = WORKER_COMMAND,
        *,
        shutdown_timeout: float = DEFAULT_SHUTDOWN_SECONDS,
    ):
        """Remember how to launch the worker and how long it may take to finish its current job."""
        self.command = list(command)
        self.shutdown_timeout = shutdown_timeout
        self.process: subprocess.Popen | None = None
        self.started_at = 0.0
        self._monitor: asyncio.Task | None = None
        self._stopping = False

    def start(self) -> None:
        """Launch the worker in its own session and begin watching for an unexpected exit."""
        environment = {**child_environment(BACKEND_ROOT), "MILVUS_CHECK_ON_STARTUP": "false"}
        self.process = subprocess.Popen(
            self.command, cwd=BACKEND_ROOT, env=environment, start_new_session=True
        )
        self.started_at = time.monotonic()
        logger.info("backend.started service=worker pid=%s embedded=true", self.process.pid)
        self._monitor = asyncio.create_task(self._watch())

    async def _watch(self) -> None:
        """Report a worker exit once. The API keeps serving, so a dead worker must not be silent."""
        while self.process is not None and self.process.poll() is None:
            await asyncio.sleep(1)
        if self._stopping or self.process is None:
            return
        lived = time.monotonic() - self.started_at
        if lived < EARLY_EXIT_SECONDS:
            logger.warning(
                "backend.worker_not_running exit_code=%s lived_s=%.1f; uploads will not be indexed "
                "by this server. If another worker already holds the lock this is expected; "
                "otherwise read the worker output above.",
                self.process.returncode,
                lived,
            )
        else:
            logger.error(
                "backend.worker_exited exit_code=%s lived_s=%.0f; new uploads will stay pending "
                "until a worker is started.",
                self.process.returncode,
                lived,
            )

    async def stop(self) -> None:
        """Ask the worker to finish its current job, then force it to stop after the timeout."""
        self._stopping = True
        if self._monitor is not None:
            self._monitor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor
        process = self.process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            await asyncio.to_thread(process.wait, self.shutdown_timeout)
        except subprocess.TimeoutExpired:
            logger.warning(
                "backend.shutdown force_kill service=worker pid=%s; an interrupted job is recovered "
                "at the next worker start",
                process.pid,
            )
            process.kill()
            await asyncio.to_thread(process.wait)
        logger.info("backend.stopped service=worker exit_code=%s", process.returncode)


def default_flask_factory():
    """Create the real Flask application, importing it only when the server actually starts."""
    from ai_services.app import create_app

    return create_app()


class MeetingASGI:
    """Serve the Flask app over ASGI and run the embedded worker for the server's lifespan."""

    def __init__(
        self,
        flask_factory: Callable[[], object] | None = None,
        worker_factory: Callable[[float], EmbeddedWorker] | None = None,
    ):
        """Create nothing yet; factories are injectable so tests never start a real app or process."""
        self._flask_factory = flask_factory or default_flask_factory
        self._worker_factory = worker_factory or (
            lambda timeout: EmbeddedWorker(shutdown_timeout=timeout)
        )
        self._flask = None
        self._wsgi = None
        self._worker = None
        self._lock = asyncio.Lock()

    async def _ensure_flask(self):
        """Build the Flask app and its ASGI bridge once, whether first needed by startup or a request."""
        async with self._lock:
            if self._wsgi is None:
                self._flask = await asyncio.to_thread(self._flask_factory)
                self._wsgi = WSGIMiddleware(self._flask, workers=WSGI_THREADS)
        return self._wsgi

    def _worker_settings(self) -> tuple[bool, float]:
        """Read whether to embed the worker and its shutdown wait from the Flask configuration."""
        config = self._flask.config
        enabled = (
            str(config.get("INGESTION_WORKER_EMBEDDED", "true")).strip().lower()
            not in _DISABLED_VALUES
        )
        try:
            timeout = float(config.get("BACKEND_SHUTDOWN_TIMEOUT") or DEFAULT_SHUTDOWN_SECONDS)
        except (TypeError, ValueError):
            timeout = DEFAULT_SHUTDOWN_SECONDS
        return enabled, timeout if timeout > 0 else DEFAULT_SHUTDOWN_SECONDS

    async def _startup(self) -> None:
        """Create the Flask app, then start the worker unless it is disabled or run elsewhere."""
        await self._ensure_flask()
        enabled, timeout = self._worker_settings()
        if enabled:
            self._worker = self._worker_factory(timeout)
            self._worker.start()
        logger.info(
            "backend.ready server=asgi worker=%s; uploads will be ingested %s",
            "embedded" if enabled else "external",
            "automatically" if enabled else "only while a separate worker is running",
        )

    async def _shutdown(self) -> None:
        """Stop the worker first so it can finish its job, then release shared connections."""
        if self._worker is not None:
            await self._worker.stop()
        if self._flask is not None:
            for name in ("milvus", "langfuse"):
                extension = self._flask.extensions.get(name)
                if extension is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(extension.close)

    async def _lifespan(self, receive, send) -> None:
        """Answer the ASGI lifespan protocol, reporting a failed startup without serving."""
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                try:
                    await self._startup()
                except Exception as error:  # noqa: BLE001 - reported by type and location only
                    log_failure(logger, "backend.startup_failed", error)
                    await send(
                        {
                            "type": "lifespan.startup.failed",
                            "message": "startup failed; see the log",
                        }
                    )
                    return
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await self._shutdown()
                await send({"type": "lifespan.shutdown.complete"})
                return

    async def __call__(self, scope, receive, send) -> None:
        """Route lifespan events to the manager and HTTP requests to Flask on the thread pool."""
        if scope["type"] == "lifespan":
            await self._lifespan(receive, send)
        elif scope["type"] == "http":
            wsgi = await self._ensure_flask()
            await wsgi(scope, receive, send)
        elif scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})


app = MeetingASGI()
