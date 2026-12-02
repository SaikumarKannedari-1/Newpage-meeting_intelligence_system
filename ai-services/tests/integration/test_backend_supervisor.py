"""Exercise process supervision using isolated child programs without cloud calls or project data."""

import fcntl
import os
import signal
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from ai_services.devserver import (
    BACKEND_ROOT,
    BackendSupervisor,
    LauncherSettings,
    child_environment,
    verify_startup_available,
)
from ai_services.storage.meeting_records import LOCAL_TENANT_ID


def command(tmp_path, name, text):
    """Write an isolated synthetic child module so subprocess tests never initialize the real backend."""
    script = tmp_path / f"{name}.py"
    script.write_text(
        '"""Synthetic supervisor-test child with no provider or database access."""\n' + text
    )
    return [sys.executable, str(script)]


def supervisor(tmp_path, *, startup=3, shutdown=1, worker_ready=True, ignore_termination=False):
    """Create a real supervisor with fake API/worker commands and an ephemeral local port."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    api = command(
        tmp_path,
        "api",
        f"""
import signal
import socket
import time
def stop(signum, frame):
    \"\"\"Exit on the same signal used for the supervised Flask process.\"\"\"
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(('127.0.0.1', {port}))
server.listen()
while True:
    time.sleep(0.02)
""",
    )
    worker = command(
        tmp_path,
        "worker",
        f"""
import os
import signal
import time
def stop(signum, frame):
    \"\"\"Exit cleanly without doing provider work.\"\"\"
    raise SystemExit(0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if {ignore_termination!r} else stop)
descriptor = int(os.environ['_MEETING_WORKER_READY_FD'])
if {worker_ready!r}:
    os.write(descriptor, b'READY\\n')
    os.close(descriptor)
while True:
    time.sleep(0.02)
""",
    )
    settings = LauncherSettings(port=port, startup_timeout=startup, shutdown_timeout=shutdown)
    environment = {**os.environ, "DATABASE_URL": f"sqlite:///{tmp_path / 'test.sqlite3'}"}
    return BackendSupervisor(
        tmp_path, settings, environment, commands={"api": api, "worker": worker}
    )


@pytest.mark.parametrize("signum,expected", [(signal.SIGTERM, 0), (signal.SIGINT, 130)])
def test_pair_reaches_ready_and_stops_both_children(tmp_path, signum, expected):
    """Launch both children once and leave neither running after a graceful stop request."""
    service = supervisor(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = executor.submit(service.run, install_signals=False)
        try:
            assert service.ready.wait(5)
            assert set(service.children) == {"api", "worker"}
            assert all(process.poll() is None for process in service.children.values())
        finally:
            service.request_stop(signum, None)
        assert task.result(timeout=5) == expected
    assert all(process.poll() is not None for process in service.children.values())
    assert not service.api_listening()


@pytest.mark.parametrize("role", ["api", "worker"])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_either_child_exit_stops_the_other_and_reports_failure(tmp_path, role, exit_code):
    """Prevent a silent API-only or worker-only backend after either service exits unexpectedly."""
    service = supervisor(tmp_path)
    service.commands[role] = command(
        tmp_path,
        "exit_child",
        f"import time\nimport sys\ntime.sleep(0.15)\nsys.exit({exit_code})\n",
    )
    assert service.run(install_signals=False) == (exit_code or 1)
    assert all(process.poll() is not None for process in service.children.values())


def test_missing_readiness_times_out_and_cleans_up(tmp_path):
    """Do not announce automatic ingestion when the worker never completes initialization."""
    service = supervisor(tmp_path, startup=0.35, worker_ready=False)
    assert service.run(install_signals=False) == 1
    assert not service.ready.is_set()
    assert all(process.poll() is not None for process in service.children.values())


def test_unresponsive_child_is_killed_after_grace_period(tmp_path, caplog):
    """Bound shutdown if a stuck child ignores SIGTERM, preserving restart recovery semantics."""
    service = supervisor(tmp_path, shutdown=0.15, ignore_termination=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        task = executor.submit(service.run, install_signals=False)
        try:
            assert service.ready.wait(5)
        finally:
            service.request_stop(signal.SIGTERM, None)
        assert task.result(timeout=5) == 0
    assert service.children["worker"].returncode == -signal.SIGKILL
    assert "force_kill service=worker" in caplog.text


def test_spawn_failure_stops_already_started_api(tmp_path):
    """Clean up the first child if launching the second fails before readiness."""
    service = supervisor(tmp_path)
    service.commands["worker"] = [str(tmp_path / "missing-python")]
    with pytest.raises(OSError):
        service.run(install_signals=False)
    assert service.children["api"].poll() is not None


def test_occupied_port_is_refused_without_starting_or_stopping_any_child(tmp_path):
    """Leave a user-owned listener untouched when the combined command is started twice."""
    with socket.socket() as existing:
        existing.bind(("127.0.0.1", 0))
        existing.listen()
        service = supervisor(tmp_path)
        service.settings = LauncherSettings(port=existing.getsockname()[1])
        with pytest.raises(RuntimeError, match="port .* unavailable"):
            service.run(install_signals=False)
        assert not service.children
        assert existing.fileno() >= 0


def test_existing_worker_lock_is_refused_without_recovery_or_termination(tmp_path):
    """Check only process ownership and preserve another worker's lock and source data."""
    service = supervisor(tmp_path)
    lock = tmp_path / "test.files" / "locks" / f"{LOCAL_TENANT_ID}.lock"
    lock.parent.mkdir(parents=True)
    with lock.open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="worker is already running"):
            service.run(install_signals=False)
        assert not service.children


@pytest.mark.parametrize(
    "url", ["sqlite:///:memory:", "sqlite://", "postgresql://example/db", "invalid-private-value"]
)
def test_unshared_or_invalid_database_configuration_is_rejected(tmp_path, url):
    """Require one shared file-backed database without echoing invalid URL values."""
    service = supervisor(tmp_path)
    with pytest.raises(RuntimeError, match="file-backed SQLite") as result:
        verify_startup_available(tmp_path, {"DATABASE_URL": url}, service.settings)
    assert "invalid-private-value" not in str(result.value)


def test_child_commands_disable_reloader_and_share_source_environment(tmp_path):
    """Start one worker alongside one API using the same interpreter, cwd and backend src tree."""
    environment = child_environment(tmp_path)
    service = BackendSupervisor(tmp_path, LauncherSettings(), environment)
    assert "--no-reload" in service.commands["api"]
    assert "--no-debugger" in service.commands["api"]
    assert service.commands["worker"][-1] == "ingestion-worker"
    assert service.commands["api"][0] == sys.executable
    assert service.commands["worker"][0] == sys.executable
    assert environment["FLASK_DEBUG"] == "0"
    assert environment["PYTHONPATH"].split(os.pathsep)[0] == str(tmp_path / "src")


def test_script_help_works_without_setting_pythonpath(tmp_path):
    """Provide a single documented command even when invoked outside the backend directory."""
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(BACKEND_ROOT / "scripts/run_backend.py"), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0
    assert "--shutdown-timeout" in result.stdout
