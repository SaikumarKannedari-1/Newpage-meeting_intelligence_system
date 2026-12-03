"""Adapt NeMo Guardrails' IORails engine to the application's two-method Guard interface.

One long-lived engine runs on a private background event loop. NeMo's own synchronous ``check``
builds a short-lived engine for every call and documents ``check_async`` for production, while
this application is synchronous Flask code, so each check is submitted to that loop and waited on
with the configured timeout. Errors from NeMo or the model provider are never reflected: callers
receive a GuardDecision or a generic exception that the runner turns into a fixed log code.
"""

import asyncio
import concurrent.futures
import contextlib
import logging
import os
import re
import threading
import weakref
from pathlib import Path

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus, RailType

from ai_services.config.guardrails import GuardrailConfigurationError, GuardrailSettings
from ai_services.guardrails.rails import GuardDecision

BACKEND_ROOT = Path(__file__).resolve().parents[3]
# A rail that failed to run is reported as "<rail name> error[: detail]", whereas a policy block
# carries just the rail's name. Provider HTTP-status failures are raised by the engine instead.
RAIL_FAILURE = re.compile(r"^[\w .\-]+ error(?::|$)")


class RailEngineError(RuntimeError):
    """A rail could not run (for example, a transport failure), as opposed to blocking content."""


async def drain_tasks() -> None:
    """Cancel every other task on the running loop and wait for each to finish unwinding.

    NeMo keeps pool workers parked on queues; stopping the loop under them makes each one
    complain when garbage-collected, so they are cancelled and awaited first.
    """
    current = asyncio.current_task()
    pending = [task for task in asyncio.all_tasks() if task is not current]
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


def stop_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Drain a background loop's tasks and then stop it; safe from any thread and at exit."""
    if loop.is_closed() or not loop.is_running():
        return
    future = asyncio.run_coroutine_threadsafe(drain_tasks(), loop)
    future.add_done_callback(lambda _: loop.call_soon_threadsafe(loop.stop))


class NemoGuard:
    """Run configured NeMo input and output rails on protected text and return fixed-code decisions."""

    def __init__(self, settings: GuardrailSettings):
        """Load the rails configuration and start the private event loop that will serve checks."""
        # NeMo logs provider errors with their message and traceback, which can echo request
        # details. Silence its own logs; the runner records error type and timing instead.
        logging.getLogger("nemoguardrails").setLevel(logging.CRITICAL)
        # The project never downloads models at runtime. This configuration needs none, and the
        # default keeps it that way if a future rail tries to fetch one (set HF_HUB_OFFLINE=0 to allow).
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        path = Path(settings.config_path)
        path = path if path.is_absolute() else BACKEND_ROOT / path
        try:
            config = RailsConfig.from_path(str(path))
            self._guardrails = Guardrails(config, require_iorails=True)
        except Exception:  # noqa: BLE001 - messages may name files or values from the configuration
            raise GuardrailConfigurationError(
                "NeMo Guardrails could not load its configuration from GUARDRAILS_CONFIG_PATH. "
                "Check config.yml, prompts.yml and that OPENAI_API_KEY is set."
            ) from None
        self._timeout = settings.timeout
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever, name="nemo-guardrails", daemon=True
        )
        self._thread.start()
        weakref.finalize(self, stop_loop, self._loop)

    def _run(self, coroutine):
        """Run a coroutine on the private loop from synchronous code, bounded by the timeout."""
        future = asyncio.run_coroutine_threadsafe(coroutine, self._loop)
        try:
            return future.result(timeout=self._timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError("guardrail check timed out") from None

    def _decide(self, rail_type: RailType, messages: list[dict]) -> GuardDecision:
        """Run exactly one rail family and translate NeMo's result into an allow or a coded block."""
        result = self._run(self._guardrails.check_async(messages, [rail_type]))
        if result.status == RailStatus.BLOCKED:
            # NeMo reports its own failures as blocks. Treating those as policy would turn an
            # outage into "declined" and bypass GUARDRAILS_ON_ERROR, so surface them as errors.
            if RAIL_FAILURE.match(result.reason or ""):
                raise RailEngineError("a guardrail failed to run")
            return GuardDecision(False, rail=result.rail or "-", reason="blocked")
        return GuardDecision()

    def check_input(self, text: str) -> GuardDecision:
        """Judge a protected question with the configured input rails."""
        return self._decide(RailType.INPUT, [{"role": "user", "content": text}])

    def check_output(self, text: str) -> GuardDecision:
        """Judge protected draft answer text with the configured output rails."""
        return self._decide(RailType.OUTPUT, [{"role": "assistant", "content": text}])

    def close(self) -> None:
        """Shut the engine down and stop the loop; used by tests and orderly shutdown."""
        if self._loop.is_closed():
            return
        with contextlib.suppress(Exception):  # shutdown must never raise into the caller
            self._run(self._guardrails.shutdown())
        stop_loop(self._loop)
        self._thread.join(timeout=5)
        if not self._loop.is_running():
            self._loop.close()
