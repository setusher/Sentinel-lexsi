import json
import urllib.request

from common.serve import serve_in_thread
from tests.conftest import FakeChatModel


def _post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def test_shim_returns_openai_shaped_chat_completion():
    model = FakeChatModel(lambda c: f"echo: {c[-1]['content']}")
    server = serve_in_thread(model, port=8731)
    try:
        resp = _post("http://127.0.0.1:8731/v1/chat/completions",
                     {"model": "local", "messages": [{"role": "user", "content": "hi there"}]})
        assert resp["object"] == "chat.completion"
        assert resp["choices"][0]["message"]["content"] == "echo: hi there"
    finally:
        server.shutdown()


def test_shim_models_endpoint():
    server = serve_in_thread(FakeChatModel(lambda c: "x"), port=8732)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8732/v1/models", timeout=5) as r:
            data = json.loads(r.read())
        assert data["data"][0]["id"] == "fake"
    finally:
        server.shutdown()
