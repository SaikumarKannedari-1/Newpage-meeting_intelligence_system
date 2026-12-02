"""Supervise one local Flask API and ingestion worker from a single backend command."""

import argparse
import fcntl
import ipaddress
import logging
import os
import select
import signal
import socket
import subprocess
import sys
from pathlib import Path
from threading import Event
from time import monotonic

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from rich.console import Console
from rich.logging import RichHandler
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from ai_services.storage.meeting_records import LOCAL_TENANT_ID

logger = logging.getLogger(__name__)
WORKER_READY_FD = "_MEETING_WORKER_READY_FD"
BACKEND_ROOT = Path(__file__).resolve().parents[2]


class LauncherSettings(BaseModel):
    """Bound local service ports and startup/shutdown waits without exposing raw environment values."""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, str_strip_whitespace=True)
    host: str = "127.0.0.1"
    port: int = Field(default=5000, ge=1, le=65535)
    startup_timeout: float = Field(default=60, gt=0, le=300, allow_inf_nan=False)
    shutdown_timeout: float = Field(default=60, gt=0, le=300, allow_inf_nan=False)

    @field_validator("host")
    @classmethod
    def validate_host(cls, value: str) -> str:
        """Allow local hostname or explicit interface addresses without arbitrary DNS lookups."""
        if value != "localhost":
            ipaddress.ip_address(value)
        return value


def child_environment(root: Path) -> dict[str, str]:
    """Share one backend environment and src path while disabling Flask's automatic reloader."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root / "src") + (
        os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    environment["FLASK_DEBUG"] = "0"
    environment.pop("WERKZEUG_RUN_MAIN", None)
    environment.pop(WORKER_READY_FD, None)
    return environment


def verify_startup_available(root: Path, environment: dict, settings: LauncherSettings) -> None:
    """Reject occupied ports, in-memory databases and an existing worker without changing their state."""
    family = socket.AF_INET6 if ":" in settings.host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((settings.host, settings.port))
    except OSError:
        raise RuntimeError(
            f"API port {settings.port} is unavailable. Stop the existing API or choose --port before starting the combined backend."
        ) from None
    try:
        url = make_url(
            environment.get("DATABASE_URL")
            or f"sqlite:///{root / 'instance/conversations.sqlite3'}"
        )
        if url.get_backend_name() != "sqlite" or url.database in (None, "", ":memory:"):
            raise ValueError
        database = Path(url.database)
        if not database.is_absolute():
            database = root / database
        lock = database.resolve().with_suffix(".files") / "locks" / f"{LOCAL_TENANT_ID}.lock"
    except (ValueError, TypeError, ArgumentError):
        raise RuntimeError(
            "DATABASE_URL must select a file-backed SQLite database shared by the API and worker."
        ) from None
    if lock.exists():
        with lock.open("a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "An ingestion worker is already running. Stop the old worker before using the combined backend command."
                ) from None
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


class BackendSupervisor:
    """Own only the API/worker children it launches and stop the pair on failure or interruption."""

    def __init__(self, root: Path, settings: LauncherSettings, environment: dict, *, commands=None):
        """Prepare process commands without importing Flask's application or starting ingestion."""
        self.root = root
        self.settings = settings
        self.environment = environment
        prefix = [sys.executable, "-m", "flask", "--app", "ai_services.app:create_app"]
        self.commands = commands or {
            "api": [
                *prefix,
                "run",
                "--no-reload",
                "--no-debugger",
                "--host",
                settings.host,
                "--port",
                str(settings.port),
            ],
            "worker": [*prefix, "ingestion-worker"],
        }
        self.children = {}
        self.stop = Event()
        self.force = Event()
        self.ready = Event()
        self.received_signal = None

    def request_stop(self, signum, frame) -> None:
        """Request graceful shutdown, escalating immediately if the operator interrupts again."""
        if self.stop.is_set():
            self.force.set()
        self.received_signal = signum
        self.stop.set()

    def api_listening(self) -> bool:
        """Probe the configured local TCP listener without requesting or logging meeting data."""
        host = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.settings.host, self.settings.host)
        try:
            with socket.create_connection((host, self.settings.port), timeout=0.15):
                return True
        except OSError:
            return False

    @staticmethod
    def signal_child(process, signum: int) -> None:
        """Signal only a child-owned process group, including any descendant processes."""
        if process.poll() is None:
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

    def shutdown(self) -> None:
        """Interrupt Flask for normal exit/telemetry flush and allow bounded worker termination."""
        logger.info("backend.shutdown phase=START")
        for name, process in self.children.items():
            self.signal_child(process, signal.SIGINT if name == "api" else signal.SIGTERM)
        deadline = monotonic() + self.settings.shutdown_timeout
        while any(process.poll() is None for process in self.children.values()):
            if self.force.is_set() or monotonic() >= deadline:
                for name, process in self.children.items():
                    if process.poll() is None:
                        logger.warning(
                            "backend.shutdown force_kill service=%s pid=%s; interrupted indexing will recover on worker restart",
                            name,
                            process.pid,
                        )
                        self.signal_child(process, signal.SIGKILL)
                break
            self.force.wait(0.05)
        for process in self.children.values():
            process.wait()
        logger.info("backend.shutdown phase=COMPLETE")

    def child_failure(self) -> int | None:
        """Report an unexpected exit without leaving the surviving service running alone."""
        for name, process in self.children.items():
            code = process.poll()
            if code is not None:
                logger.error(
                    "backend.child_exited service=%s exit_code=%s; stopping paired service, see preceding child logs for the cause",
                    name,
                    code,
                )
                return code if code > 0 else 1
        return None

    def run(self, *, install_signals: bool = True) -> int:
        """Start the pair once, monitor readiness/exits, and clean up on every exit path."""
        verify_startup_available(self.root, self.environment, self.settings)
        handlers = {}
        read_fd, write_fd = os.pipe()
        try:
            if install_signals:
                for signum in (signal.SIGINT, signal.SIGTERM):
                    handlers[signum] = signal.signal(signum, self.request_stop)
            self.children["api"] = subprocess.Popen(
                self.commands["api"], cwd=self.root, env=self.environment, start_new_session=True
            )
            logger.info(
                "backend.started service=api pid=%s host=%s port=%s",
                self.children["api"].pid,
                self.settings.host,
                self.settings.port,
            )
            deadline = monotonic() + self.settings.startup_timeout
            # The API initializes/validates SQLite first, avoiding simultaneous fresh-schema creation.
            while not self.stop.is_set():
                failure = self.child_failure()
                if failure is not None:
                    return failure
                if self.api_listening():
                    break
                if monotonic() >= deadline:
                    logger.error(
                        "backend.startup timed_out service=api timeout_s=%s",
                        self.settings.startup_timeout,
                    )
                    return 1
                self.stop.wait(0.05)
            if self.stop.is_set():
                return 130 if self.received_signal == signal.SIGINT else 0
            worker_environment = {
                **self.environment,
                "MILVUS_CHECK_ON_STARTUP": "false",
                WORKER_READY_FD: str(write_fd),
            }
            self.children["worker"] = subprocess.Popen(
                self.commands["worker"],
                cwd=self.root,
                env=worker_environment,
                start_new_session=True,
                pass_fds=(write_fd,),
            )
            os.close(write_fd)
            write_fd = None
            logger.info("backend.started service=worker pid=%s", self.children["worker"].pid)
            worker_ready = False
            while not self.stop.is_set():
                failure = self.child_failure()
                if failure is not None:
                    return failure
                if not self.ready.is_set():
                    if not worker_ready and select.select([read_fd], [], [], 0)[0]:
                        worker_ready = os.read(read_fd, 16) == b"READY\n"
                    if worker_ready and self.api_listening():
                        self.ready.set()
                        logger.info(
                            "backend.ready api=http://%s:%s worker=running; uploads will be ingested automatically",
                            self.settings.host,
                            self.settings.port,
                        )
                    elif monotonic() >= deadline:
                        logger.error(
                            "backend.startup timed_out timeout_s=%s api_and_worker_not_ready",
                            self.settings.startup_timeout,
                        )
                        return 1
                self.stop.wait(0.1)
            return 130 if self.received_signal == signal.SIGINT else 0
        finally:
            try:
                self.shutdown()
            finally:
                os.close(read_fd)
                if write_fd is not None:
                    os.close(write_fd)
                for signum, handler in handlers.items():
                    signal.signal(signum, handler)


def main(argv=None) -> int:
    """Read backend settings and supervise both services from the same virtual environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host")
    parser.add_argument("--port")
    parser.add_argument("--startup-timeout")
    parser.add_argument("--shutdown-timeout")
    args = parser.parse_args(argv)
    load_dotenv(BACKEND_ROOT / ".env")
    names = {
        "host": "FLASK_RUN_HOST",
        "port": "FLASK_RUN_PORT",
        "startup_timeout": "BACKEND_STARTUP_TIMEOUT",
        "shutdown_timeout": "BACKEND_SHUTDOWN_TIMEOUT",
    }
    try:
        settings = LauncherSettings(
            **{
                field: value
                for field, name in names.items()
                if (value := getattr(args, field) or os.environ.get(name)) not in (None, "")
            }
        )
    except ValidationError as error:
        fields = ", ".join(sorted({names[item["loc"][0]] for item in error.errors()}))
        parser.error(f"Invalid backend launcher settings: {fields}.")
    colors = os.environ.get("LOG_COLORS", "true").lower() in {"true", "1", "yes"}
    handler = RichHandler(
        console=Console(stderr=True, force_terminal=colors),
        show_path=False,
        markup=False,
        rich_tracebacks=False,
        log_time_format="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(logging.Formatter("%(name)s | %(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        return BackendSupervisor(BACKEND_ROOT, settings, child_environment(BACKEND_ROOT)).run()
    except (OSError, RuntimeError) as error:
        # Do not print an OSError filename/command/environment that may contain local secrets.
        logger.error(
            "backend.startup_failed reason=%s",
            str(error)
            if isinstance(error, RuntimeError)
            else "Could not launch backend child processes; check the virtual environment and filesystem permissions.",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
