"""Verify the uvicorn entry point: HTTP bridging, lifespan, and the embedded ingestion worker."""

import asyncio
import importlib
import logging
import sys
from pathlib import Path

import httpx
import pytest

from ai_services import main
from ai_services.main import EmbeddedWorker, MeetingASGI

BACKEND_ROOT = Path(__file__).resolve().parents[2]
TRANSCRIPT = b"[00:01] Priya: Friday was proposed.\n[00:02] Arun: Monday was confirmed."


class FakeWorker:
    """Record start and stop so tests can assert lifecycle and ordering without a process."""

    def __init__(self, events, timeout):
        """Share one event list with the test and remember the shutdown wait it was given."""
        self.events, self.timeout = events, timeout

    def start(self):
        """Record that the server started the worker."""
        self.events.append("worker.start")

    async def stop(self):
        """Record that the server stopped the worker."""
        self.events.append("worker.stop")


class RecordingConnection:
    """Stand in for a shared connection so shutdown ordering is observable."""

    def __init__(self, events, name):
        """Remember where and under which name to record the close."""
        self.events, self.name = events, name

    def close(self):
        """Record that shared resources were released."""
        self.events.append(f"{self.name}.close")


def make_asgi(app, events=None, **config):
    """Wrap the test Flask app with injected factories so nothing real is started."""
    events = events if events is not None else []
    app.config.update(config)
    app.extensions["milvus"] = RecordingConnection(events, "milvus")
    app.extensions["langfuse"] = RecordingConnection(events, "langfuse")
    return MeetingASGI(
        flask_factory=lambda: app, worker_factory=lambda timeout: FakeWorker(events, timeout)
    ), events


async def run_lifespan(asgi, during=None):
    """Drive startup, an optional action while serving, then shutdown; return what the app sent."""
    inbound, outbound = asyncio.Queue(), asyncio.Queue()
    task = asyncio.create_task(asgi({"type": "lifespan"}, inbound.get, outbound.put))
    await inbound.put({"type": "lifespan.startup"})
    sent = [await asyncio.wait_for(outbound.get(), 30)]
    result = None
    if sent[0]["type"] == "lifespan.startup.complete":
        result = await during() if during else None
        await inbound.put({"type": "lifespan.shutdown"})
        sent.append(await asyncio.wait_for(outbound.get(), 30))
    await asyncio.wait_for(task, 30)
    return sent, result


def client_for(asgi):
    """An HTTP client that talks to the ASGI app in-process, as uvicorn would."""
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi), base_url="http://test")


def test_importing_the_entry_point_creates_nothing():
    """Import must be cheap and side-effect free so tools and tests can load the module safely."""
    assert main.app._flask is None and main.app._wsgi is None and main.app._worker is None


def test_http_requests_reach_flask_including_multipart_uploads(app):
    """Routing, headers and streamed request bodies survive the WSGI-to-ASGI bridge."""
    asgi, _ = make_asgi(app, INGESTION_WORKER_EMBEDDED="false")

    async def scenario():
        """Send a listing, a multipart upload and a wrong-type request through the app."""
        async with client_for(asgi) as client:
            listing = await client.get("/api/conversations", params={"limit": 1})
            preview = await client.post(
                "/api/conversations/files/preview",
                files={"files": ("review.txt", TRANSCRIPT, "text/plain")},
            )
            wrong = await client.post("/api/conversations/files/preview", json={"x": 1})
            return listing, preview, wrong

    listing, preview, wrong = asyncio.run(scenario())
    assert listing.status_code == 200 and listing.headers["x-request-id"] != "-"
    assert preview.status_code == 200 and preview.json()["files"][0]["turns"]
    assert wrong.status_code == 415  # Flask's own validation, not an ASGI error


def test_lifespan_starts_the_worker_and_stops_it_before_closing_shared_connections(app):
    """The worker finishes its job first; only then are connections released."""
    asgi, events = make_asgi(app, BACKEND_SHUTDOWN_TIMEOUT="12")

    async def serving():
        """Record that the server was handling requests between startup and shutdown."""
        events.append("serving")

    sent, _ = asyncio.run(run_lifespan(asgi, serving))
    assert [message["type"] for message in sent] == [
        "lifespan.startup.complete",
        "lifespan.shutdown.complete",
    ]
    assert events == ["worker.start", "serving", "worker.stop", "milvus.close", "langfuse.close"]
    assert asgi._worker.timeout == 12.0


@pytest.mark.parametrize("value", ["false", "FALSE", "0", "no", "off"])
def test_embedded_worker_can_be_disabled(app, value):
    """With INGESTION_WORKER_EMBEDDED off, an externally run worker is expected instead."""
    asgi, events = make_asgi(app, INGESTION_WORKER_EMBEDDED=value)
    asyncio.run(run_lifespan(asgi))
    assert "worker.start" not in events and "worker.stop" not in events


@pytest.mark.parametrize(("value", "expected"), [("true", 60.0), ("", 60.0), ("nonsense", 60.0)])
def test_worker_is_embedded_by_default_and_a_bad_timeout_falls_back(app, value, expected):
    """Anything that is not an explicit "off" embeds the worker; a bad timeout uses 60 s."""
    asgi, events = make_asgi(app, BACKEND_SHUTDOWN_TIMEOUT=value)
    asyncio.run(run_lifespan(asgi))
    assert events[0] == "worker.start" and asgi._worker.timeout == expected


def test_startup_failure_is_reported_without_serving_or_leaking_details(caplog):
    """A broken app fails the server's startup, and the log carries only type and location."""

    def broken():
        """Simulate create_app failing with a message that must not be logged."""
        raise RuntimeError("private-config-detail")

    asgi = MeetingASGI(flask_factory=broken, worker_factory=lambda timeout: FakeWorker([], timeout))
    with caplog.at_level(logging.INFO, logger="ai_services"):
        sent, _ = asyncio.run(run_lifespan(asgi))
    assert [message["type"] for message in sent] == ["lifespan.startup.failed"]
    assert "backend.startup_failed" in caplog.text and "private-config-detail" not in caplog.text
    assert "private-config-detail" not in str(sent)


def test_first_request_builds_the_app_when_the_server_skips_lifespan(app):
    """With uvicorn's --lifespan off, the app is still created lazily on the first request."""
    asgi, events = make_asgi(app)

    async def scenario():
        """Make one request with no lifespan startup and return the response."""
        async with client_for(asgi) as client:
            return await client.get("/api/conversations")

    assert asyncio.run(scenario()).status_code == 200
    assert asgi._flask is app and "worker.start" not in events  # no lifespan, so no worker either


def test_websocket_connections_are_refused_cleanly(app):
    """Flask has no websocket routes; refuse politely rather than crash the connection handler."""
    asgi, _ = make_asgi(app)

    async def scenario():
        """Connect a websocket to the app and return the first message it sends back."""
        inbound, outbound = asyncio.Queue(), asyncio.Queue()
        await inbound.put({"type": "websocket.connect"})
        await asgi({"type": "websocket"}, inbound.get, outbound.put)
        return await outbound.get()

    assert asyncio.run(scenario()) == {"type": "websocket.close", "code": 1008}


def test_embedded_worker_starts_and_stops_a_real_child_process():
    """The child runs in its own session and is terminated promptly on shutdown."""

    async def scenario():
        """Start a sleeping child, confirm it runs, stop it and return its exit code."""
        worker = EmbeddedWorker(
            [sys.executable, "-c", "import time; time.sleep(60)"], shutdown_timeout=5
        )
        worker.start()
        assert worker.process.poll() is None
        await worker.stop()
        return worker.process.returncode

    assert asyncio.run(scenario()) is not None


def test_a_worker_that_exits_immediately_is_reported_but_never_stops_the_api(caplog):
    """If another worker holds the lock, this server warns and keeps serving the API."""

    async def scenario():
        """Start a child that exits at once and wait for the warning to be logged."""
        worker = EmbeddedWorker([sys.executable, "-c", "raise SystemExit(3)"], shutdown_timeout=5)
        worker.start()
        for _ in range(60):
            if "backend.worker_not_running" in caplog.text:
                break
            await asyncio.sleep(0.1)
        await worker.stop()

    with caplog.at_level(logging.INFO, logger="ai_services"):
        asyncio.run(scenario())
    assert "backend.worker_not_running exit_code=3" in caplog.text


def test_a_worker_that_dies_later_is_logged_as_an_error(monkeypatch, caplog):
    """An unexpected death after a healthy start must be loud, since uploads would stay pending."""
    monkeypatch.setattr(main, "EARLY_EXIT_SECONDS", 0.0)

    async def scenario():
        """Start a child that exits after the early-exit window and wait for the log line."""
        worker = EmbeddedWorker([sys.executable, "-c", "raise SystemExit(5)"], shutdown_timeout=5)
        worker.start()
        for _ in range(60):
            if "backend.worker_exited" in caplog.text:
                break
            await asyncio.sleep(0.1)
        await worker.stop()

    with caplog.at_level(logging.INFO, logger="ai_services"):
        asyncio.run(scenario())
    assert "backend.worker_exited exit_code=5" in caplog.text


def test_a_worker_that_ignores_sigterm_is_killed_after_the_timeout(caplog):
    """Shutdown cannot hang: after the grace period the child is force-killed and the job recovers later."""
    program = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(60)"

    async def scenario():
        """Stop a SIGTERM-ignoring child with a short timeout and return its exit code."""
        worker = EmbeddedWorker([sys.executable, "-c", program], shutdown_timeout=0.5)
        worker.start()
        await asyncio.sleep(1.5)  # let the child install its handler
        await worker.stop()
        return worker.process.returncode

    with caplog.at_level(logging.INFO, logger="ai_services"):
        code = asyncio.run(scenario())
    assert code is not None and "backend.shutdown force_kill service=worker" in caplog.text


def test_the_app_main_shim_exposes_the_same_application(monkeypatch):
    """`uvicorn app.main:app` must resolve to exactly the application `ai_services.main` defines."""
    monkeypatch.syspath_prepend(str(BACKEND_ROOT))
    sys.modules.pop("app.main", None)
    shim = importlib.import_module("app.main")
    assert shim.app is main.app and shim.__all__ == ["app"]
