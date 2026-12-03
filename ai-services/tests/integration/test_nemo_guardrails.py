"""Drive the full Q&A route through the real NeMo adapter, with a fake OpenAI-compatible provider."""

import _socket
import gc
import json
import logging
import shutil
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from ai_services.guardrails.rails import INPUT_DECLINED, OUTPUT_DECLINED
from tests.fakes_openai import FakeOpenAI
from tests.integration.test_meeting_evidence import evidence_setup as evidence_setup  # noqa: PLC0414 - Explicit pytest fixture export.
from tests.integration.test_qa_api import install_guard, question
from tests.integration.test_qa_api import qa_api as qa_api  # noqa: PLC0414 - Explicit pytest fixture export.

PRODUCTION_CONFIG = Path(__file__).resolve().parents[2] / "config" / "guardrails"
pytestmark = pytest.mark.filterwarnings("error::pytest.PytestUnraisableExceptionWarning")


@pytest.fixture
def nemo(client, qa_api, tmp_path, monkeypatch):
    """Enable the real NeMo adapter through settings only; ``replies`` scripts the self-check model."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    replies = {"input": "No", "output": "No"}

    def decide(prompt: str) -> str:
        """Answer the output policy prompt and the input policy prompt independently."""
        return replies["output"] if "Assistant answer:" in prompt else replies["input"]

    with FakeOpenAI(decide) as fake:
        # The shared app fixture rejects every socket connect so tests can never reach a real
        # provider. Allow exactly this fake server's address and keep rejecting everything else.
        rejecting_connect = socket.socket.connect
        fake_address = ("127.0.0.1", fake.server.server_address[1])

        def connect_to_fake_only(sock, address, *args):
            """Pass the fake server through to the real connect; defer all else to the guard."""
            if address == fake_address:
                return _socket.socket.connect(sock, address)
            return rejecting_connect(sock, address, *args)

        monkeypatch.setattr(socket.socket, "connect", connect_to_fake_only)
        directory = tmp_path / "guardrails"
        shutil.copytree(PRODUCTION_CONFIG, directory)
        document = yaml.safe_load((directory / "config.yml").read_text())
        document["models"][0]["parameters"] = {"base_url": fake.url}
        (directory / "config.yml").write_text(yaml.safe_dump(document))

        def enable(**config):
            """Turn guardrails on with no injected guard so the service builds the adapter itself."""
            install_guard(client, None, **{"GUARDRAILS_CONFIG_PATH": str(directory), **config})

        yield SimpleNamespace(fake=fake, replies=replies, enable=enable, directory=directory)
        runner = client.application.extensions["qa_service"]._guardrails_runner
        if runner is not None and hasattr(runner.guard, "close"):
            runner.guard.close()
    gc.collect()


def test_blocked_question_is_declined_with_the_protected_text_sent_to_the_model(
    client, qa_api, nemo
):
    """The self-check model sees the aliased question, never the original name, and no chat call runs."""
    _, _, ids, session, models, _ = qa_api
    nemo.replies["input"] = "Yes"
    nemo.enable()
    response = question(client, session, ids, content="What did Priya agree?")
    answer = response.json["answer"]
    assert response.status_code == 201 and answer["status"] == "declined"
    assert answer["claims"][0]["text"] == INPUT_DECLINED
    assert all(model.calls == 0 for model in models)
    assert nemo.fake.requests == 1
    assert 'User message: "What did Speaker 1 agree?"' in nemo.fake.prompts[0]
    assert "Priya" not in nemo.fake.prompts[0]


def test_blocked_draft_is_declined_before_review_and_original_names_stay_local(
    client, qa_api, nemo
):
    """The output policy sees protected draft text only, and a block skips verification."""
    _, _, ids, session, models, _ = qa_api
    nemo.replies["output"] = "Yes"
    nemo.enable()
    response = question(client, session, ids)
    answer = response.json["answer"]
    assert response.status_code == 201 and answer["claims"][0]["text"] == OUTPUT_DECLINED
    assert nemo.fake.requests == 2 and models[0].calls == 2
    output_prompt = nemo.fake.prompts[1]
    assert "Assistant answer:" in output_prompt
    assert "Priya" not in output_prompt and "Arun" not in output_prompt


def test_allowed_question_is_answered_normally_with_both_rails_consulted(client, qa_api, nemo):
    """With both rails passing, the answer is the usual verified one."""
    _, _, ids, session, _, _ = qa_api
    nemo.enable()
    response = question(client, session, ids)
    assert response.status_code == 201 and response.json["answer"]["status"] == "answered"
    assert nemo.fake.requests == 2


def test_shadow_mode_records_would_block_but_never_blocks(client, qa_api, nemo, caplog):
    """Shadow mode measures the real rails on real questions without affecting anyone."""
    _, _, ids, session, _, _ = qa_api
    nemo.replies.update(input="Yes", output="Yes")
    nemo.enable(GUARDRAILS_MODE="shadow")
    with caplog.at_level(logging.INFO, logger="ai_services"):
        response = question(client, session, ids)
    assert response.json["answer"]["status"] == "answered"
    assert caplog.text.count("decision=would_block") == 2
    assert "rail=self_check_input" in caplog.text and "rail=self_check_output" in caplog.text


@pytest.mark.parametrize(("on_error", "status"), [("open", "answered"), ("closed", "declined")])
def test_provider_outage_follows_the_error_policy(client, qa_api, nemo, on_error, status):
    """When the self-check model is down, GUARDRAILS_ON_ERROR decides, and no detail leaks."""
    _, _, ids, session, _, _ = qa_api
    nemo.fake.status = 500
    nemo.enable(GUARDRAILS_ON_ERROR=on_error)
    response = question(client, session, ids)
    assert response.status_code == 201 and response.json["answer"]["status"] == status
    assert "simulated failure" not in json.dumps(response.json)


def test_unusable_rails_configuration_is_an_operator_visible_failure(
    client, qa_api, nemo, tmp_path
):
    """A wrong GUARDRAILS_CONFIG_PATH stops the question loudly instead of running unprotected."""
    _, _, ids, session, _, _ = qa_api
    nemo.enable(GUARDRAILS_CONFIG_PATH=str(tmp_path / "private-dir-name"))
    response = question(client, session, ids)
    assert response.status_code == 503 and response.json["error"]["code"] == "qa_not_configured"
    assert "GUARDRAILS_CONFIG_PATH" in response.json["error"]["message"]
    assert "private-dir-name" not in json.dumps(response.json)
