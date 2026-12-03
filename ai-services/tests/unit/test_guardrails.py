"""Verify guardrail settings, modes and error policy, and that no text ever reaches the logs."""

import logging

import pytest

from ai_services.api.qa_errors import RETRYABLE_REASONS, public_qa_error
from ai_services.config.guardrails import GuardrailConfigurationError, GuardrailSettings
from ai_services.guardrails import rails
from ai_services.guardrails.rails import (
    INPUT_DECLINED,
    OUTPUT_DECLINED,
    GuardDecision,
    GuardrailDeclined,
    GuardrailRunner,
    NullGuard,
    build_guard,
    declined_answer,
    safe_code,
)

SECRET = "private-question-or-answer-text"


class ScriptedGuard:
    """Return a fixed decision, or raise, for each stage and remember what text it was given."""

    def __init__(self, input_result=None, output_result=None):
        """Default to allowing; pass a GuardDecision, or an exception to raise."""
        self.results = {
            "input": input_result or GuardDecision(),
            "output": output_result or GuardDecision(),
        }
        self.seen = {"input": [], "output": []}

    def respond(self, stage, text):
        """Record the text and produce the scripted result for this stage."""
        self.seen[stage].append(text)
        result = self.results[stage]
        if isinstance(result, BaseException):
            raise result
        return result

    def check_input(self, text):
        """Scripted input rail."""
        return self.respond("input", text)

    def check_output(self, text):
        """Scripted output rail."""
        return self.respond("output", text)


def runner(guard, **settings):
    """Build a runner with explicit settings."""
    return GuardrailRunner(guard, GuardrailSettings(**settings))


def test_settings_default_to_off_and_normalize_case():
    """Never enable guardrails, or their cost, unless an operator asks."""
    defaults = GuardrailSettings.from_config({})
    assert (defaults.mode, defaults.on_error, defaults.timeout) == ("off", "open", 10)
    parsed = GuardrailSettings.from_config(
        {
            "GUARDRAILS_MODE": " ENFORCE ",
            "GUARDRAILS_ON_ERROR": "Closed",
            "GUARDRAILS_TIMEOUT_SECONDS": "5",
        }
    )
    assert (parsed.mode, parsed.on_error, parsed.timeout) == ("enforce", "closed", 5)


@pytest.mark.parametrize(
    "bad",
    [
        {"GUARDRAILS_MODE": "banana-secret"},
        {"GUARDRAILS_ON_ERROR": "maybe"},
        {"GUARDRAILS_TIMEOUT_SECONDS": "0"},
        {"GUARDRAILS_TIMEOUT_SECONDS": "999"},
        {"GUARDRAILS_TIMEOUT_SECONDS": "soon"},
    ],
)
def test_invalid_settings_fail_safely_without_echoing_values(bad):
    """Report which setting family is wrong, never what was typed."""
    with pytest.raises(GuardrailConfigurationError) as failure:
        GuardrailSettings.from_config(bad)
    assert "GUARDRAILS_MODE" in str(failure.value) and "banana-secret" not in str(failure.value)


def test_off_mode_never_calls_the_guard():
    """Spend nothing when disabled."""
    guard = ScriptedGuard(GuardDecision(False, "jailbreak", "x"))
    active = runner(guard, mode="off")
    active.check_input(SECRET)
    active.check_output(SECRET)
    assert guard.seen == {"input": [], "output": []}


def test_shadow_mode_records_would_block_but_never_blocks(caplog):
    """Measure a rail on real traffic without changing any user's experience."""
    guard = ScriptedGuard(GuardDecision(False, "jailbreak", "prompt_injection"))
    with caplog.at_level(logging.INFO, logger="ai_services"):
        runner(guard, mode="shadow").check_input(SECRET)
    assert "qa.guardrail stage=input mode=shadow decision=would_block rail=jailbreak" in caplog.text
    assert "reason=prompt_injection" in caplog.text and SECRET not in caplog.text


def test_enforce_mode_declines_a_block_with_fixed_codes_and_message():
    """Raise a decline carrying only the stage, codes and the user-facing message."""
    blocked = GuardDecision(False, "content_safety", "toxicity")
    with pytest.raises(GuardrailDeclined) as failure:
        runner(ScriptedGuard(output_result=blocked), mode="enforce").check_output(SECRET)
    decline = failure.value
    assert (decline.stage, decline.reason, decline.decision) == (
        "output",
        "guardrail_output_blocked",
        blocked,
    )
    assert decline.message == OUTPUT_DECLINED and SECRET not in str(decline)
    with pytest.raises(GuardrailDeclined) as failure:
        runner(ScriptedGuard(GuardDecision(False)), mode="enforce").check_input(SECRET)
    assert failure.value.message == INPUT_DECLINED


def test_allowed_decisions_pass_in_every_mode(caplog):
    """An allow is logged, never raised."""
    for mode in ("shadow", "enforce"):
        with caplog.at_level(logging.INFO, logger="ai_services"):
            runner(ScriptedGuard(), mode=mode).check_input(SECRET)
    assert caplog.text.count("decision=allow") == 2


@pytest.mark.parametrize("failure", [RuntimeError(SECRET), TimeoutError(SECRET), "not-a-decision"])
def test_rail_errors_follow_the_on_error_policy_without_logging_text(failure, caplog):
    """Fail open (allow, logged) or closed (decline), and never reflect the error message."""
    guard = ScriptedGuard(failure)
    with caplog.at_level(logging.WARNING, logger="ai_services"):
        runner(guard, mode="enforce", on_error="open").check_input(SECRET)
        runner(guard, mode="shadow", on_error="closed").check_input(SECRET)  # shadow never blocks
        with pytest.raises(GuardrailDeclined) as closed:
            runner(guard, mode="enforce", on_error="closed").check_input(SECRET)
    assert closed.value.decision.reason == "rail_error"
    assert caplog.text.count("decision=error") == 3 and SECRET not in caplog.text


def test_guard_supplied_labels_are_sanitized_before_logging(caplog):
    """A rail's own labels cannot inject log fields or carry long text."""
    assert safe_code("a b=c\nd") == "a_b?c_d" and len(safe_code("x" * 500)) == 60
    assert safe_code("self check input") == "self_check_input"
    guard = ScriptedGuard(GuardDecision(True, "rail name\nforged=1", "r" * 200))
    with caplog.at_level(logging.INFO, logger="ai_services"):
        runner(guard, mode="shadow").check_input("text")
    assert "forged=1" not in caplog.text and "\n" not in caplog.records[-1].getMessage()


def test_build_guard_is_a_no_op_when_off_and_explains_a_missing_adapter(monkeypatch):
    """Never silently skip configured guardrails: a missing adapter is an operator-visible error."""
    assert isinstance(build_guard(GuardrailSettings(mode="off")), NullGuard)

    def missing(name):
        """Pretend the adapter module does not exist."""
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(rails.importlib, "import_module", missing)
    with pytest.raises(GuardrailConfigurationError, match="adapter has not been added"):
        build_guard(GuardrailSettings(mode="shadow"))

    def missing_package(name):
        """Pretend the adapter exists but the nemoguardrails package does not."""
        raise ModuleNotFoundError(name="nemoguardrails")

    monkeypatch.setattr(rails.importlib, "import_module", missing_package)
    with pytest.raises(GuardrailConfigurationError, match="install the nemoguardrails package"):
        build_guard(GuardrailSettings(mode="enforce"))


def test_declines_are_answers_not_errors_and_are_never_retried():
    """A decline is stored like any answer, uses its own status, and has no retry path."""
    answer = declined_answer(INPUT_DECLINED)
    assert answer["status"] == "declined" and answer["limited"] is True
    assert answer["claims"] == [{"text": INPUT_DECLINED, "citations": [], "unresolved": True}]
    assert not {r for r in RETRYABLE_REASONS if r.startswith("guardrail")}
    assert (
        public_qa_error(GuardrailConfigurationError("operator detail"))[0]["code"]
        == "qa_not_configured"
    )
