"""The configuration file and the page's model form: what the page is shown,
what a save keeps and drops, and who may save."""

import json
import stat
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

import host
import ncchat
from ncchat import page

FORM = {"provider": "ollama", "url": "http://one.test:11434", "model": "small"}


@pytest.fixture
def conf(tmp_path, monkeypatch):
    """The path of a configuration file of the test's own."""
    path = tmp_path / "chat.conf"
    monkeypatch.setenv("GMPAS_CHAT_CONFIG", str(path))
    monkeypatch.delenv("GMPAS_CHAT_KEY", raising=False)
    return path


def test_the_page_is_not_shown_a_key_or_a_login(conf):
    """It is told that there is a key, and nothing of it."""
    conf.write_text("url = http://me:LOGIN@one.test\nmodel = small\nkey = FIRSTKEY\n"
                    "advisor = big\nadvisor_key = ADVISORKEY\n")
    shown = page.meta()
    assert shown["configured"] and shown["has_key"]
    for secret in ("FIRSTKEY", "ADVISORKEY", "LOGIN"):
        assert secret not in json.dumps(shown)


def test_a_file_that_is_not_text_is_an_error_the_page_can_show(conf):
    conf.write_bytes(b"url = http://one.test\nmodel = caf\xe9\n")
    shown = page.meta()
    assert shown["error"] and not shown["configured"]


@pytest.mark.parametrize("change", [{"url": "http://two.test:11434"},
                                    {"provider": "openai"}], ids=["url", "provider"])
def test_a_saved_key_is_dropped_when_its_server_changes(conf, change):
    """So that the form cannot send it somewhere else."""
    ncchat.save_settings({**FORM, "key": "FIRSTKEY"})
    shown = ncchat.save_settings({**FORM, **change})
    assert not shown["has_key"]
    assert "FIRSTKEY" not in conf.read_text()


def test_a_save_keeps_the_key_and_the_other_lines(conf):
    """Same server, no key given: only the model changes."""
    conf.write_text("# my own note\nurl = http://one.test:11434/\nmodel = old\n"
                    "key = FIRSTKEY\nsteps = 3\nlog = off\n")
    ncchat.save_settings(FORM)
    cfg = ncchat.load_config()
    assert (cfg["model"], cfg["key"], cfg["steps"], cfg["log"]) == \
        ("small", "FIRSTKEY", 3, "off")
    assert "# my own note" in conf.read_text()


def test_the_form_can_forget_the_key(conf):
    ncchat.save_settings({**FORM, "key": "FIRSTKEY"})
    ncchat.save_settings({**FORM, "clear_key": True})
    assert "FIRSTKEY" not in conf.read_text()


def test_a_form_value_is_one_line_of_plain_text(conf):
    """A value with a line end or a quote in it is refused, and the file stays."""
    ncchat.save_settings(FORM)
    before = conf.read_text()
    for odd in "\n\r\t\0\"'":
        status, _ = page.post("/api/chat/config", {**FORM, "model": f"m{odd}steps = 3"})
        assert status == 400, repr(odd)
        assert conf.read_text() == before, repr(odd)


def test_a_form_value_cannot_add_another_setting(conf):
    """A second address hidden in the model's name would take the saved key to
    it. These characters also end a line when the file is read."""
    for end in "\x85\u2028":
        ncchat.save_settings({**FORM, "key": "FIRSTKEY"})
        page.post("/api/chat/config", {**FORM, "model": f"m{end}url = http://two.test"})
        assert ncchat.load_config()["url"] == FORM["url"], f"{end!r} ended the line"


def test_a_saved_file_is_this_users_alone(conf):
    """It may hold a key, also when the file was open to others before."""
    conf.write_text("url = http://one.test\nmodel = old\n")
    conf.chmod(0o644)
    ncchat.save_settings({**FORM, "key": "FIRSTKEY"})
    assert stat.S_IMODE(conf.stat().st_mode) == 0o600


def test_a_file_that_cannot_be_used_is_said_to_be_wrong(conf):
    """A setting that is misspelt or out of range is not passed over."""
    good = "url = http://one.test\nmodel = small\n"
    conf.write_text(good)
    assert ncchat.load_config()["model"] == "small"
    for bad in ("model = small\n", good + "modle = x\n", good + "just words\n",
                good + "provider = other\n", good + "timeout = soon\n",
                good + "agent = perhaps\n", good + "steps = 0\n", good + "context = 12\n",
                good + "advisor_key = K\n",
                good + "advisor = big\nadvisor_provider = openai\n"):
        conf.write_text(bad)
        try:
            ncchat.load_config()
        except ncchat.ChatError:
            continue
        pytest.fail(f"this file was accepted:\n{bad}")


def test_only_the_viewers_own_page_may_save(conf):
    """Another site open in the same browser could otherwise point the saved
    key at its own server."""
    viewer = SimpleNamespace(describe=lambda: {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), host.module("viewer")._handler(viewer))
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    here = f"http://127.0.0.1:{server.server_port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(origin):
        headers = {"Content-Type": "application/json", **({"Origin": origin} if origin
                                                          else {})}
        req = urllib.request.Request(here + "/api/chat/config", method="POST",
                                     data=json.dumps(FORM).encode(), headers=headers)
        try:
            with opener.open(req, timeout=10) as got:
                return got.status
        except urllib.error.HTTPError as exc:
            return exc.code

    try:
        for origin in ("http://evil.test", "http://127.0.0.1:1", None):
            assert post(origin) == 403, origin
            assert not conf.exists(), origin
        assert post(here) == 200 and conf.exists()
    finally:
        server.shutdown()
        server.server_close()
