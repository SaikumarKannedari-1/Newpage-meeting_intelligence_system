"""Exercise the real NeMo Guardrails engine and the production prompts against a fake provider."""

import gc
import logging
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ai_services.config.guardrails import GuardrailConfigurationError, GuardrailSettings
from ai_services.guardrails.nemo import NemoGuard, RailEngineError
from ai_services.guardrails.rails import (
    GuardDecision,
    GuardrailDeclined,
    GuardrailRunner,
    build_guard,
)
from tests.fakes_openai import FakeOpenAI

# Any unraisable exception means the engine was not shut down cleanly.
pytestmark = pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")
PRODUCTION_CONFIG = Path(__file__).resolve().parents[2] / "config" / "guardrails"
SECRET = "zebra-secret-question-text"


def make_config(directory: Path, base_url: str) -> Path:
    """Copy the production rails config and point its model at a local fake provider."""
    shutil.copytree(PRODUCTION_CONFIG, directory)
    document = yaml.safe_load((directory / "config.yml").read_text())
    document["models"][0]["parameters"] = {"base_url": base_url}
    (directory / "config.yml").write_text(yaml.safe_dump(document))
    return directory


@pytest.fixture
def rails(tmp_path, monkeypatch):
    """A real NemoGuard whose self-check model is a scripted fake; replies via ``answers['reply']``."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    answers = {"reply": "No"}
    with FakeOpenAI(lambda prompt: answers["reply"]) as fake:
        directory = make_config(tmp_path / "guardrails", fake.url)
        guard = NemoGuard(GuardrailSettings(mode="enforce", timeout=5, config_path=str(directory)))
        yield SimpleNamespace(guard=guard, fake=fake, answers=answers, directory=directory)
        guard.close()
    gc.collect()  # surface leaked worker tasks here, inside the test that caused them


def test_allowed_and_blocked_decisions_use_fixed_codes(rails):
    """A "No" allows, a "Yes" blocks, and the decision carries only the rail name and a fixed code."""
    assert rails.guard.check_input("What was decided?") == GuardDecision()
    rails.answers["reply"] = "Yes"
    assert rails.guard.check_input("What was decided?") == GuardDecision(
        False, "self_check_input", "blocked"
    )
    assert rails.guard.check_output("An answer.") == GuardDecision(
        False, "self_check_output", "blocked"
    )
    rails.answers["reply"] = "No"
    assert rails.guard.check_output("An answer.") == GuardDecision()


def test_prompts_carry_the_meeting_policy_and_only_the_protected_text(rails):
    """The model is shown the production policy plus exactly the text handed to the guard."""
    rails.guard.check_input("What did Speaker 1 agree?")
    rails.guard.check_output("Speaker 1 agreed to Friday.")
    question_prompt, answer_prompt = rails.fake.prompts
    assert "transcripts of selected meetings" in " ".join(
        question_prompt.split()
    )  # YAML wraps lines
    assert 'User message: "What did Speaker 1 agree?"' in question_prompt
    assert 'Assistant answer: "Speaker 1 agreed to Friday."' in answer_prompt
    assert "Reply with exactly one word: Yes or No." in question_prompt


@pytest.mark.parametrize("reply", ["maybe", "I cannot decide", ""])
def test_ambiguous_replies_fail_closed(rails, reply):
    """Anything that is not a clear "No" blocks, which is why shadow mode comes before enforce."""
    rails.answers["reply"] = reply
    assert rails.guard.check_input("What was decided?").allowed is False


def test_provider_errors_raise_so_the_error_policy_decides(rails):
    """An outage must surface as an error (not a silent block) so open/closed applies."""
    rails.fake.status = 500
    with pytest.raises(Exception, match="Error invoking LLM"):
        rails.guard.check_input("hello")
    settings = {"mode": "enforce", "config_path": str(rails.directory)}
    GuardrailRunner(rails.guard, GuardrailSettings(on_error="open", **settings)).check_input(
        "hello"
    )
    with pytest.raises(GuardrailDeclined) as closed:
        GuardrailRunner(rails.guard, GuardrailSettings(on_error="closed", **settings)).check_input(
            "hello"
        )
    assert closed.value.decision.reason == "rail_error"
    rails.fake.status = 200
    assert rails.guard.check_input("hello").allowed is True  # the engine recovers


def test_a_transport_failure_is_an_error_not_a_policy_block(tmp_path, monkeypatch):
    """NeMo reports an unreachable provider as a "block"; it must follow GUARDRAILS_ON_ERROR instead."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    with FakeOpenAI(lambda prompt: "No") as fake:
        directory = make_config(tmp_path / "down", fake.url)
    # The fake server is now stopped, so connecting to its address is refused.
    guard = NemoGuard(GuardrailSettings(mode="enforce", timeout=5, config_path=str(directory)))
    try:
        with pytest.raises(RailEngineError):
            guard.check_input("hello")
        settings = {"mode": "enforce", "config_path": str(directory)}
        GuardrailRunner(guard, GuardrailSettings(on_error="open", **settings)).check_input("hello")
        with pytest.raises(GuardrailDeclined) as closed:
            GuardrailRunner(guard, GuardrailSettings(on_error="closed", **settings)).check_output(
                "hello"
            )
        assert closed.value.decision.reason == "rail_error"
    finally:
        guard.close()


def test_timeout_is_enforced_and_the_engine_recovers(tmp_path, monkeypatch):
    """A stalled provider is cut off at the configured timeout without wedging later checks."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    with FakeOpenAI(lambda prompt: "No") as fake:
        directory = make_config(tmp_path / "slow", fake.url)
        guard = NemoGuard(
            GuardrailSettings(mode="enforce", timeout=0.5, config_path=str(directory))
        )
        try:
            fake.delay = 2
            with pytest.raises(TimeoutError):
                guard.check_input("hello")
            fake.delay = 0
            assert guard.check_input("hello").allowed is True
        finally:
            guard.close()


def test_no_text_or_provider_detail_reaches_logs_even_if_the_provider_echoes_it(
    rails, caplog, capfd
):
    """Provider errors can echo a prompt; neither our logs nor NeMo's may carry it."""
    rails.fake.status = 500
    rails.fake.error_text = lambda prompt: f"echo of the request: {prompt}"
    runner = GuardrailRunner(rails.guard, GuardrailSettings(mode="enforce", on_error="open"))
    with caplog.at_level(logging.DEBUG):
        runner.check_input(SECRET)
        rails.fake.status = 200
        rails.answers["reply"] = "Yes"
        with pytest.raises(GuardrailDeclined):
            runner.check_output(SECRET)
    streams = capfd.readouterr()
    assert SECRET not in caplog.text and SECRET not in streams.out + streams.err
    assert "decision=error error_type=" in caplog.text


def test_concurrent_checks_share_one_engine_and_one_thread(rails):
    """Many Flask request threads can check at once through a single long-lived engine."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        decisions = list(pool.map(rails.guard.check_input, [f"question {n}" for n in range(24)]))
    assert all(decision.allowed for decision in decisions) and rails.fake.requests == 24
    assert len([t for t in threading.enumerate() if t.name == "nemo-guardrails"]) == 1


def test_configuration_problems_are_operator_visible_and_do_not_echo_paths(tmp_path, monkeypatch):
    """A missing key or config yields one clear error that never reveals the configured path."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for config_path in (str(PRODUCTION_CONFIG), str(tmp_path / "private-dir-name")):
        with pytest.raises(GuardrailConfigurationError) as failure:
            NemoGuard(GuardrailSettings(mode="shadow", config_path=config_path))
        assert "OPENAI_API_KEY" in str(failure.value)
        assert "private-dir-name" not in str(failure.value)


def test_model_downloads_stay_disabled_unless_an_operator_allows_them(tmp_path, monkeypatch):
    """Keep the project's no-runtime-download rule, while respecting an explicit override."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    with FakeOpenAI(lambda prompt: "No") as fake:
        directory = make_config(tmp_path / "offline", fake.url)
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        NemoGuard(GuardrailSettings(mode="shadow", config_path=str(directory))).close()
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        NemoGuard(GuardrailSettings(mode="shadow", config_path=str(directory))).close()
        assert os.environ["HF_HUB_OFFLINE"] == "0"


def test_build_guard_returns_the_adapter_when_enabled_and_close_is_idempotent(
    tmp_path, monkeypatch
):
    """The factory wires the real adapter, and shutting down twice is harmless."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    with FakeOpenAI(lambda prompt: "No") as fake:
        directory = make_config(tmp_path / "factory", fake.url)
        guard = build_guard(GuardrailSettings(mode="shadow", config_path=str(directory)))
        assert isinstance(guard, NemoGuard) and guard.check_input("hello").allowed
        guard.close()
        guard.close()
