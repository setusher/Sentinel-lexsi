"""A tiny OpenAI-compatible shim over a ``ChatModel``.

CuratorKIT (and other LiteLLM-based tools) generate by calling an OpenAI-style
``POST {api_base}/chat/completions`` endpoint. Rather than install vLLM (which
pins its own torch and can clash with Colab's), this exposes the already-loaded
``HFChatModel`` as that endpoint from a stdlib HTTP server thread — no extra
dependencies, Colab's torch untouched.

Usage (in a notebook)::

    from common.serve import serve_in_thread
    server = serve_in_thread(chat, port=8000)      # chat = HFChatModel
    # point CuratorKIT at it:
    #   llm_model="openai/local", llm_api_base="http://127.0.0.1:8000/v1", llm_api_key="x"
    ...
    server.shutdown()

Only the chat-completions shape LiteLLM needs is implemented; it is a local,
single-process convenience, not a production server.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from common.logging import get_logger
from common.model import ChatModel, GenerationConfig

log = get_logger("sentinel_lexsi.serve")


def _make_handler(chat: ChatModel, gen: GenerationConfig | None):
    gen_lock = threading.Lock()  # one shared model — serialise generation across requests

    class Handler(BaseHTTPRequestHandler):
        def _json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path.rstrip("/").endswith("/models"):
                self._json(200, {"object": "list",
                                 "data": [{"id": getattr(chat, "name", "local"), "object": "model"}]})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json(400, {"error": "invalid json"})
                return
            messages = body.get("messages")
            if messages is None and "prompt" in body:  # /v1/completions fallback
                messages = [{"role": "user", "content": body["prompt"]}]
            with gen_lock:
                reply = chat.generate([list(messages or [])], gen)[0]
            model_name = body.get("model", getattr(chat, "name", "local"))
            self._json(200, {
                "id": "chatcmpl-local", "object": "chat.completion", "model": model_name,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": reply},
                             "text": reply}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            })

        def log_message(self, *args: Any) -> None:  # silence per-request logging
            pass

    return Handler


def serve_in_thread(chat: ChatModel, gen: GenerationConfig | None = None,
                    host: str = "127.0.0.1", port: int = 8000,
                    max_tries: int = 20) -> ThreadingHTTPServer:
    """Start the shim in a daemon thread and return the server (call ``.shutdown()``).

    If ``port`` is busy (e.g. a previous server from an interrupted cell is still
    holding it), the next free port is used — so re-running the serve cell never
    crashes with ``Address already in use``. Read the chosen port from
    ``server.server_address[1]`` to build the API base URL.
    """
    handler = _make_handler(chat, gen)
    last_err: OSError | None = None
    for candidate in range(port, port + max_tries):
        try:
            server = ThreadingHTTPServer((host, candidate), handler)
        except OSError as exc:  # port in use — try the next one
            last_err = exc
            continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        log.info("serving %s at http://%s:%d/v1", getattr(chat, "name", "model"), host, candidate)
        return server
    raise last_err if last_err else OSError("no free port")
