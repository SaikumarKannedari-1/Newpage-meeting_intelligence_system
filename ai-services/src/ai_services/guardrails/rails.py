"""Run input and output guardrails around Q&A with off, shadow and enforce modes.

Guards see only protected text: the input rail gets the masked and aliased question, and the
output rail gets draft claim text before original speaker names are restored locally. Logs carry
fixed codes and timings, never question or answer text.
"""

import importlib
import logging
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

from ai_services.config.guardrails import GuardrailConfigurationError, GuardrailSettings

logger = logging.getLogger(__name__)

INPUT_DECLINED = (
    "I can't help with that request. I can answer questions about your selected meeting "
    "transcripts."
)
OUTPUT_DECLINED = (
    "I couldn't share that answer because it didn't meet the content guidelines. "
    "Try rephrasing your question."
)
_MESSAGES = {"input": INPUT_DECLINED, "output": OUTPUT_DECLINED}


def safe_code(value: object) -> str:
    """Turn a guard-supplied label into a short, log-safe code: spaces become underscores."""
    text = re.sub(r"\s+", "_", str(value).strip())
    return re.sub(r"[^A-Za-z0-9_.:\-]", "?", text)[:60] or "-"


@dataclass(frozen=True)
class GuardDecision:
    """Outcome of one rail check; ``rail`` and ``reason`` are sanitized codes, never user text."""

    allowed: bool = True
    rail: str = "-"
    reason: str = "-"

    def __post_init__(self) -> None:
        """Sanitize labels once so every log line and exception built from them is safe."""
        object.__setattr__(self, "rail", safe_code(self.rail))
        object.__setattr__(self, "reason", safe_code(self.reason))


class Guard(Protocol):
    """The two-method boundary an in-process or remote guardrail engine must implement."""

    def check_input(self, text: str) -> GuardDecision:
        """Judge a protected question before any model sees it."""
        ...

    def check_output(self, text: str) -> GuardDecision:
        """Judge protected draft answer text before it is verified and shown."""
        ...


class NullGuard:
    """Allow everything; used when guardrails are off."""

    def check_input(self, text: str) -> GuardDecision:
        """Allow any question."""
        return GuardDecision()

    def check_output(self, text: str) -> GuardDecision:
        """Allow any answer."""
        return GuardDecision()


class GuardrailDeclined(RuntimeError):
    """Signal that enforcement blocked a stage; a decline is an answer, never a failure to retry."""

    def __init__(self, stage: str, decision: GuardDecision):
        """Keep only the stage, fixed codes and the user-facing message."""
        super().__init__(f"guardrail {stage} declined")
        self.stage = stage
        self.decision = decision
        self.reason = f"guardrail_{stage}_blocked"
        self.message = _MESSAGES[stage]


def declined_answer(message: str) -> dict:
    """Build the stored answer for a declined request in the same shape as any other answer."""
    return {
        "status": "declined",
        "claims": [{"text": message, "citations": [], "unresolved": True}],
        "limited": True,
    }


class GuardrailRunner:
    """Apply the configured mode and error policy to a guard and log every outcome safely."""

    def __init__(self, guard: Guard, settings: GuardrailSettings):
        """Keep one guard and its immutable settings for the life of the service."""
        self.guard, self.settings = guard, settings

    def check_input(self, text: str) -> None:
        """Check a protected question; raise GuardrailDeclined only when enforcing a block."""
        self._check("input", self.guard.check_input, text)

    def check_output(self, text: str) -> None:
        """Check protected draft answer text; raise GuardrailDeclined only when enforcing a block."""
        self._check("output", self.guard.check_output, text)

    def _check(self, stage: str, check, text: str) -> None:
        """Run one rail, then allow, record or block it according to mode and error policy."""
        mode = self.settings.mode
        if mode == "off":
            return
        started = perf_counter()
        try:
            decision = check(text)
            if not isinstance(decision, GuardDecision):
                raise TypeError("guard returned an unsupported decision")
        except Exception as error:  # noqa: BLE001 - never reflect guard or provider messages
            logger.warning(
                "qa.guardrail stage=%s mode=%s decision=error error_type=%s on_error=%s "
                "duration_ms=%.0f",
                stage,
                mode,
                type(error).__name__,
                self.settings.on_error,
                (perf_counter() - started) * 1000,
            )
            if mode == "enforce" and self.settings.on_error == "closed":
                raise GuardrailDeclined(stage, GuardDecision(False, "-", "rail_error")) from None
            return
        outcome = "allow" if decision.allowed else ("block" if mode == "enforce" else "would_block")
        logger.info(
            "qa.guardrail stage=%s mode=%s decision=%s rail=%s reason=%s duration_ms=%.0f",
            stage,
            mode,
            outcome,
            safe_code(decision.rail),
            safe_code(decision.reason),
            (perf_counter() - started) * 1000,
        )
        if not decision.allowed and mode == "enforce":
            raise GuardrailDeclined(stage, decision)


def build_guard(settings: GuardrailSettings) -> Guard:
    """Return the configured guard: a no-op when off, otherwise the NeMo Guardrails adapter."""
    if settings.mode == "off":
        return NullGuard()
    try:
        module = importlib.import_module("ai_services.guardrails.nemo")
    except ModuleNotFoundError as error:
        missing = error.name or ""
        detail = (
            "install the nemoguardrails package"
            if missing and missing != "ai_services.guardrails.nemo"
            else "the NeMo Guardrails adapter has not been added yet"
        )
        raise GuardrailConfigurationError(
            f"GUARDRAILS_MODE is {settings.mode} but {detail}. "
            "Set GUARDRAILS_MODE=off or finish the guardrails setup."
        ) from None
    return module.NemoGuard(settings)
