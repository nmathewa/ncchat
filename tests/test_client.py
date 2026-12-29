"""Conformance tests for `client.py` and `checks.py`: the two files another
project may copy. They are loaded by path, with neither ncchat nor a viewer, so
this file can be copied with them: change `SOURCE`."""

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parent.parent / "src" / "ncchat"


def load(name):
    spec = importlib.util.spec_from_file_location(f"alone_{name}", SOURCE / f"{name}.py")
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


client, checks = load("client"), load("checks")

#: recorded replies, one a provider, and what `answer` must read from each
REPLIES = {
    "ollama": {"message": {"content": "hi"}, "prompt_eval_count": 7, "eval_count": 3},
    "openai": {"choices": [{"message": {"content": "hi"}}],
               "usage": {"prompt_tokens": 7, "completion_tokens": 3}},
    "anthropic": {"content": [{"type": "text", "text": "hi"}],
                  "usage": {"input_tokens": 7, "output_tokens": 3}},
}


@pytest.mark.parametrize("provider", client.PROVIDERS)
def test_a_reply_is_read_with_its_tokens_and_an_image_goes_in_the_providers_shape(provider):
    assert client.answer(provider, REPLIES[provider]) == {
        "text": "hi", "calls": [], "usage": {"in": 7, "out": 3}}
    shown = {"role": "user", "content": "see", "images": ["QUJD"]}
    wire = client.as_wire(provider, [shown])
    assert "QUJD" in json.dumps(wire) and "see" in json.dumps(wire)


def test_the_key_is_not_sent_where_a_server_redirects_nor_shown():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen.append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()

        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    cfg = {"provider": "openai", "url": f"http://127.0.0.1:{server.server_port}",
           "model": "m", "key": "sk-secret", "timeout": 5}
    try:
        with pytest.raises(client.ChatError) as error:
            client.send(cfg, [{"role": "user", "content": "x"}])
    finally:
        server.shutdown()
        server.server_close()
    assert seen == ["Bearer sk-secret", None] and "sk-secret" not in str(error.value)


@pytest.mark.parametrize("retry, tries", [(False, 1), (True, 2)])
def test_a_request_that_timed_out_is_tried_again_only_when_asked(monkeypatch, retry, tries):
    made = []

    def urlopen(req, timeout):
        made.append(req)
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(client.ChatError):
        client.send({"url": "http://x", "model": "m", "timeout": 1,
                     "retry_timeout": retry}, [{"role": "user", "content": "x"}])
    assert len(made) == tries


def test_a_number_the_facts_do_not_give_is_found():
    assert checks.unread_numbers("850 hPa peaks at 291 K", "level 85000 Pa") == ["291"]
