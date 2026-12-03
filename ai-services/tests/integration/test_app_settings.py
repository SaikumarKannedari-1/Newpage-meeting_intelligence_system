"""Verify settings documented in .env.example actually reach the running app's configuration."""

import re
from pathlib import Path

from ai_services.app import create_app
from ai_services.config.guardrails import GuardrailSettings
from ai_services.config.qa import QASettings

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"
FAMILIES = ("QA_", "GUARDRAILS_", "INGESTION_", "BACKEND_")
# Read straight from the environment by scripts/run_backend.py, never through the Flask config.
LAUNCHER_ONLY = {"BACKEND_STARTUP_TIMEOUT"}


def documented_settings() -> dict[str, str]:
    """Return every uncommented QA_* and GUARDRAILS_* assignment in .env.example."""
    pairs = re.findall(
        r"^([A-Z][A-Z0-9_]*)=(.*)$", ENV_EXAMPLE.read_text(encoding="utf-8"), re.MULTILINE
    )
    return {
        name: value.strip()
        for name, value in pairs
        if name.startswith(FAMILIES) and name not in LAUNCHER_ONLY
    }


def build_app(tmp_path, monkeypatch, overrides):
    """Create the app after setting real environment variables, as a deployment would."""
    monkeypatch.setenv("MILVUS_CHECK_ON_STARTUP", "false")
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    return create_app({"TESTING": True, "DATABASE_URL": f"sqlite:///{tmp_path / 'c.sqlite3'}"})


def test_every_documented_qa_and_guardrail_setting_reaches_the_app_config(tmp_path, monkeypatch):
    """Regression: GUARDRAILS_MODE and QA_AUTO_RETRIES were documented but silently ignored."""
    documented = documented_settings()
    assert {"GUARDRAILS_MODE", "QA_AUTO_RETRIES", "QA_MAX_MODEL_CALLS"} <= set(documented)
    app = build_app(tmp_path, monkeypatch, documented)
    try:
        missing = sorted(name for name in documented if name not in app.config)
        assert not missing, f"documented but never copied from the environment: {missing}"
    finally:
        app.extensions["conversation_store"].engine.dispose()


def test_environment_values_change_the_effective_settings(tmp_path, monkeypatch):
    """Changing the environment must change behavior: modes, error policy, limits and retries."""
    app = build_app(
        tmp_path,
        monkeypatch,
        {
            "GUARDRAILS_MODE": "shadow",
            "GUARDRAILS_ON_ERROR": "closed",
            "GUARDRAILS_TIMEOUT_SECONDS": "7",
            "GUARDRAILS_CONFIG_PATH": "elsewhere/rails",
            "QA_AUTO_RETRIES": "0",
        },
    )
    try:
        rails = GuardrailSettings.from_config(app.config)
        assert (rails.mode, rails.on_error, rails.timeout, rails.config_path) == (
            "shadow",
            "closed",
            7,
            "elsewhere/rails",
        )
        qa = QASettings.from_config({**app.config, "OPENAI_CHAT_MODEL": "m", "OPENAI_API_KEY": "k"})
        assert qa.auto_retries == 0
    finally:
        app.extensions["conversation_store"].engine.dispose()


def test_defaults_when_nothing_is_set_keep_guardrails_off_and_one_retry(tmp_path, monkeypatch):
    """With a clean environment, behavior and cost are unchanged from before guardrails existed."""
    # Empty strings, not deletion: create_app loads the developer's .env but never overrides a
    # variable that is already set, so this keeps the test independent of that file.
    app = build_app(tmp_path, monkeypatch, dict.fromkeys(documented_settings(), ""))
    try:
        assert GuardrailSettings.from_config(app.config).mode == "off"
        assert (
            QASettings.from_config(
                {**app.config, "OPENAI_CHAT_MODEL": "m", "OPENAI_API_KEY": "k"}
            ).auto_retries
            == 1
        )
    finally:
        app.extensions["conversation_store"].engine.dispose()


def test_env_example_declares_every_setting_exactly_once():
    """A repeated key makes the example misleading: whichever copy loads last silently wins."""
    names = re.findall(
        r"^([A-Z][A-Z0-9_]*)=", ENV_EXAMPLE.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert len(names) > 20  # guards against the pattern matching nothing
    assert sorted({name for name in names if names.count(name) > 1}) == []
