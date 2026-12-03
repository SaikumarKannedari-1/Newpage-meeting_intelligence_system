"""Serve a tiny OpenAI-compatible chat-completions endpoint so NeMo Guardrails runs offline in tests."""

import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self


class FakeOpenAI:
    """Answer chat-completion requests with text chosen by a callable and remember each prompt."""

    def __init__(self, decide: Callable[[str], str]):
        """Bind a function that maps the rendered prompt to the model's reply text."""
        self.decide = decide
        self.prompts: list[str] = []
        self.requests = 0
        self.status = 200  # set to 500, 401, ... to simulate a failing provider
        self.delay = 0.0  # seconds to wait before replying, to simulate a slow provider
        self.error_text: Callable[[str], str] | None = None  # error message built from the prompt
        owner = self

        class Handler(BaseHTTPRequestHandler):
            """Handle POSTs to /v1/chat/completions and ignore everything else."""

            def do_POST(self):
                """Return a chat completion whose content is decided from the posted messages."""
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                prompt = "\n".join(
                    str(message.get("content", "")) for message in body.get("messages", [])
                )
                owner.requests += 1
                owner.prompts.append(prompt)
                if owner.delay:
                    time.sleep(owner.delay)
                content = owner.decide(prompt)
                if owner.status != 200:
                    message = owner.error_text(prompt) if owner.error_text else "simulated failure"
                    error = json.dumps(
                        {"error": {"message": message, "type": "server_error"}}
                    ).encode()
                    self.send_response(owner.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(error)))
                    self.end_headers()
                    self.wfile.write(error)
                    return
                payload = json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body.get("model", "fake"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                """Keep test output quiet."""

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        """Base URL to place in a model's ``parameters.base_url``."""
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> Self:
        """Start serving in a background thread."""
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        """Stop serving and release the port."""
        self.server.shutdown()
        self.server.server_close()
