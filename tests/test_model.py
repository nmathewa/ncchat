"""Requests that reach a model over HTTP: where the keys go, the tool loop for
each provider, the advisor, server errors and the log. A small server on this
machine stands in for every model."""

import json
import stat
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

import ncchat
from ncchat import page

ERA5 = json.loads(Path(__file__).with_name("chat_eval_meta.json").read_text())["era5"]
#: words no code can place, so the model is asked
REQUEST = "surprise me with something pretty"
VIEW = "var = t\ntime = 0\nlevel = 0\n"
BAD = "var = nosuchfield"
WORSE = "var = nosuchfieldeither"
PROSE = "I will now draw the temperature field for you."


class Model:
    """A model server. It gives its answers in order, the last one for ever.
    An answer is the JSON body, or (status, headers, body)."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []
        model = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers.get("Content-Length") or 0)
                self.answer(json.loads(self.rfile.read(size) or b"{}"))

            def do_GET(self):
                self.answer({})

            def answer(self, body):
                model.asked.append(SimpleNamespace(
                    path=self.path, body=body,
                    headers={k.lower(): v for k, v in self.headers.items()}))
                got = model.answers.pop(0) if len(model.answers) > 1 else model.answers[0]
                got = got() if callable(got) else got
                status, headers, got = got if isinstance(got, tuple) else (200, {}, got)
                data = json.dumps(got).encode()
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(0.01,),
                         daemon=True).start()

    def heard(self) -> str:
        """Everything this server was sent, as text."""
        return json.dumps([vars(a) for a in self.asked])


@pytest.fixture
def model(monkeypatch):
    """Makes stand-in servers, and lets a request go to them and nowhere else."""
    made = []

    def make(*answers):
        made.append(Model(*answers))
        return made[-1]

    real = urllib.request.urlopen

    def urlopen(req, *args, **kw):
        assert any(req.full_url.startswith(m.url + "/") for m in made), req.full_url
        return real(req, *args, **kw)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("no_proxy", "*")
    yield make
    for m in made:
        m.server.shutdown()
        m.server.server_close()


@pytest.fixture(autouse=True)
def own_files(tmp_path, monkeypatch):
    """A configuration and a log of the test's own, and no real pauses."""
    monkeypatch.setenv("GMPAS_CHAT_CONFIG", str(tmp_path / "chat.conf"))
    monkeypatch.setenv("GMPAS_CHAT_LOG", str(tmp_path / "chat.jsonl"))
    monkeypatch.delenv("GMPAS_CHAT_KEY", raising=False)
    monkeypatch.setattr(ncchat.time, "sleep", lambda seconds: None)


def say(text, *calls):
    """An Ollama answer: text, and tool calls as (name, arguments)."""
    return {"message": {"role": "assistant", "content": text, "tool_calls": [
        {"function": {"name": name, "arguments": args}} for name, args in calls]}}


def configured(tmp_path, first, *lines):
    """The configuration as it is read from a file naming `first`."""
    path = tmp_path / "chat.conf"
    path.write_text("\n".join([f"url = {first.url}", "model = small", *lines]) + "\n")
    return ncchat.load_config()


def ask(cfg, text=REQUEST, viewer=None, meta=ERA5, **kw):
    return ncchat.ask(text, meta, VIEW, cfg=cfg, viewer=viewer, **kw)


def tool_results(asked) -> list[str]:
    """What the tools answered, in one request to an Ollama model."""
    return [m["content"] for m in asked.body["messages"] if m["role"] == "tool"]


# --------------------------------------------------------------------- keys

@pytest.mark.parametrize("where", ["file", "environment"])
def test_an_advisor_elsewhere_never_gets_the_first_models_key(
        model, tmp_path, monkeypatch, where):
    """The first model's key stays at the first model's address."""
    first, advisor = model(say(BAD)), model(say("var = u"))
    if where == "environment":
        monkeypatch.setenv("GMPAS_CHAT_KEY", "FIRSTKEY")
    cfg = configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}",
                     *["key = FIRSTKEY"] * (where == "file"))
    assert ask(cfg)["by"] == "big"
    assert "FIRSTKEY" in first.heard()
    assert "FIRSTKEY" not in advisor.heard()


def test_a_redirect_does_not_take_the_key_to_another_server(model, tmp_path):
    """A key is never sent to an address it was not given for."""
    other = model({})
    first = model((302, {"Location": other.url + "/api/chat"}, {}))
    with pytest.raises(ncchat.ChatError):
        ask(configured(tmp_path, first, "key = FIRSTKEY"))
    assert "FIRSTKEY" not in other.heard()


def test_a_new_address_in_the_form_does_not_get_the_advisors_key(model, tmp_path):
    """An advisor with no address of its own follows the first model's, but a
    key saved for the old address must not follow with it."""
    old, new = model(say("var = u")), model(say(BAD))
    configured(tmp_path, old, "advisor = big", "advisor_key = ADVISORKEY")
    ncchat.save_settings({"provider": "ollama", "url": new.url, "model": "small"})
    with pytest.raises(ncchat.ChatError):
        ask(None)
    assert new.asked
    assert "ADVISORKEY" not in new.heard()


def test_keys_are_not_in_the_answer_the_log_or_the_mistakes(model, tmp_path):
    first, advisor = model(say(BAD)), model(say("var = u"))
    cfg = configured(tmp_path, first, "key = FIRSTKEY", "advisor = big",
                     f"advisor_url = {advisor.url}", "advisor_key = ADVISORKEY")
    answer = json.dumps(ask(cfg))
    kept = [(tmp_path / name).read_text() for name in ("chat.jsonl", "chat-mistakes.md")]
    for text in (answer, *kept):
        assert "FIRSTKEY" not in text and "ADVISORKEY" not in text


def test_a_key_the_server_repeats_is_not_shown(model, tmp_path, monkeypatch):
    """Some servers quote the key they refuse; the page must not get it."""
    first = model((401, {}, {"error": {"message": "Incorrect API key: FIRSTKEY"}}))
    configured(tmp_path, first, "key = FIRSTKEY")
    viewer = SimpleNamespace(describe=lambda: ERA5)
    status, answer = page.get("/api/chat", {"text": REQUEST}, viewer)
    assert status == 400
    assert "FIRSTKEY" not in json.dumps(answer)


# ----------------------------------------------------------------- the agent

def openai_answer(*calls):
    return {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": f"id-{name}", "type": "function",
         "function": {"name": name, "arguments": json.dumps(args)}}
        for name, args in calls]}}]}


def anthropic_answer(*calls):
    return {"content": [{"type": "tool_use", "id": f"id-{name}", "name": name,
                         "input": args} for name, args in calls]}


def check_ollama(asked):
    assert asked.path == "/api/chat"
    assert asked.headers["authorization"] == "Bearer KEY"
    call, result = asked.body["messages"][-2:]
    assert call["tool_calls"][0]["function"] == {"name": "check_script",
                                                 "arguments": {"script": "var = u"}}
    assert (result["role"], result["tool_name"]) == ("tool", "check_script")
    return result["content"]


def check_openai(asked):
    assert asked.path == "/chat/completions"
    assert asked.headers["authorization"] == "Bearer KEY"
    call, result = asked.body["messages"][-2:]
    sent = call["tool_calls"][0]
    assert json.loads(sent["function"]["arguments"]) == {"script": "var = u"}
    assert result["role"] == "tool"
    assert result["tool_call_id"] == sent["id"] == "id-check_script"
    return result["content"]


def check_anthropic(asked):
    assert asked.path == "/v1/messages"
    assert asked.headers["x-api-key"] == "KEY"
    assert asked.body["system"]
    assert {m["role"] for m in asked.body["messages"]} == {"user", "assistant"}
    call, result = asked.body["messages"][-2:]
    assert call["content"][-1]["input"] == {"script": "var = u"}
    (block,) = result["content"]
    assert block["type"] == "tool_result"
    assert block["tool_use_id"] == call["content"][-1]["id"] == "id-check_script"
    return block["content"]


@pytest.mark.parametrize("provider, answer, check", [
    ("ollama", lambda *calls: say("", *calls), check_ollama),
    ("openai", openai_answer, check_openai),
    ("anthropic", anthropic_answer, check_anthropic)],
    ids=["ollama", "openai", "anthropic"])
def test_a_tool_run_in_each_providers_form(model, tmp_path, provider, answer, check):
    """The model checks a script, reads the result in its provider's own form,
    and ends the run with apply."""
    first = model(answer(("check_script", {"script": "var = u"})),
                  answer(("apply", {"script": "var = u", "message": "as asked"})))
    got = ask(configured(tmp_path, first, f"provider = {provider}", "key = KEY"))
    assert got["state"]["var"] == "u"
    assert "# as asked" in got["script"]
    assert len(first.asked) == 2
    assert check(first.asked[1]).startswith("accepted")


def test_a_model_without_tools_is_asked_the_one_shot_way(model, tmp_path):
    first = model((400, {}, {"error": "small does not support tools"}), say("var = u"))
    assert ask(configured(tmp_path, first))["state"]["var"] == "u"
    assert "tools" in first.asked[0].body
    assert "tools" not in first.asked[1].body


def test_a_model_that_never_stops_calling_tools_is_asked_once_more(model, tmp_path):
    """After `steps` rounds the tools are taken away and the question put again."""
    looking = say("", ("describe_file", {}))
    first = model(looking, looking, say("var = u"))
    assert ask(configured(tmp_path, first, "steps = 2"))["state"]["var"] == "u"
    assert ["tools" in a.body for a in first.asked] == [True, True, False]


def test_a_faulty_tool_call_is_answered_with_an_error(model, tmp_path):
    """The model reads what was wrong with its call, and the run goes on."""
    first = model(say("", ("check_script", "{not json"), ("check_script", ["var = u"]),
                      ("check_script", {"script": 5}), ("rm", {"path": "/"})),
                  say("var = u"))
    assert ask(configured(tmp_path, first))["state"]["var"] == "u"
    results = tool_results(first.asked[1])
    assert len(results) == 4
    assert all(r.startswith("error: ") for r in results), results


def test_no_tool_call_can_break_the_request(model, tmp_path):
    """A fault in a call is an answer too, never an exception."""
    for call in [({"name": "check_script"}, {}), ("check_script", "[" * 100_000)]:
        first = model(say("", call), say("var = u"))
        try:
            got = ask(configured(tmp_path, first))
        except Exception as exc:
            pytest.fail(f"the call {str(call)[:50]} raised {exc!r}")
        assert got["state"]["var"] == "u"


def test_a_number_is_read_at_the_level_named_by_its_value(model, tmp_path):
    """"850" is the 850 hPa level, not level number 850; the answer gives the
    viewer's number with its units, its step and its level."""
    read = []

    def probe(lon, lat, var, step, level):
        read.append((lon, lat, var, step, level))
        return {"cell": 7, "lon": lon, "lat": lat, "value": 291.5}

    first = model(say("", ("value_at", {"var": "t", "lon": 147, "lat": -2,
                                        "level": 850, "time": "2012-02-13 02:00"})),
                  say("# it is 291.5 K"))
    with pytest.raises(ncchat.ChatError, match="291.5"):
        ask(configured(tmp_path, first), viewer=SimpleNamespace(probe=probe))
    assert read == [(147.0, -2.0, "t", 2, ERA5["variables"][0]["level_values"].index(850))]
    (said,) = tool_results(first.asked[1])
    for part in ("291.5 K", "850 hPa", "2012-02-13 02:00"):
        assert part in said


def test_tool_arguments_are_never_evaluated(model, tmp_path):
    """A script or a field that is Python code is refused, not run."""
    mark = tmp_path / "ran"
    code = f"__import__('pathlib').Path({str(mark)!r}).touch()"
    viewer = SimpleNamespace(probe=lambda *a: {"cell": 0, "lon": 0, "lat": 0, "value": 1.0})
    first = model(say("", ("check_script", {"script": f"shade({code})"}),
                      ("value_at", {"var": code, "lon": 0, "lat": 0})), say("var = u"))
    ask(configured(tmp_path, first), viewer=viewer)
    script, number = tool_results(first.asked[1])
    assert script.startswith("refused: ") and number.startswith("error: ")
    assert not mark.exists()


def test_a_model_that_only_talks_is_nudged_once(model, tmp_path):
    """It is told once to write the script; its next reply is taken as it is."""
    first = model(*[say(PROSE)] * 4, say("var = u"))
    with pytest.raises(ncchat.ChatError):
        ask(configured(tmp_path, first))
    assert len(first.asked) == 2


@pytest.mark.parametrize("agent", ["on", "off"])
def test_a_number_nobody_read_is_not_shown(model, tmp_path, agent):
    """Seen with a real model: "the difference is 1.2 K", with no tool called,
    where the file says -0.2 K. It is sent back once, then not shown."""
    first = model(say("# the difference is 1.2 K"))
    with pytest.raises(ncchat.ChatError) as got:
        ask(configured(tmp_path, first, f"agent = {agent}"))
    assert got.value.kind == "unread" and "1.2" not in str(got.value)
    assert "1.2" in first.asked[1].body["messages"][-1]["content"]


def test_a_number_that_was_read_is_shown(model, tmp_path):
    """Sent back, the model reads the value; what it then says of it, rounded
    here, is the answer. A number the file's description has needs no reading."""
    viewer = SimpleNamespace(
        describe=lambda: ERA5,
        probe=lambda lon, lat, var, time, level: {
            "cell": 1, "value": 287.46, "lon": lon, "lat": lat})
    place = ("value_at", {"var": "t", "lon": 147, "lat": -2})
    for replies, answer in [
            ([say("# it is 1.2 K"), say("", place), say("# it is 287.5 K")], "287.5"),
            ([say("# the levels include 850 hPa")], "850")]:
        first = model(*replies)
        with pytest.raises(ncchat.ChatError, match=answer) as got:
            ask(configured(tmp_path, first), viewer=viewer)
        assert got.value.kind == "said"
        assert len(first.asked) == len(replies)


# --------------------------------------------------------------- the advisor

def test_the_model_can_ask_the_advisor(model, tmp_path):
    """The advisor gets the question and what the tools have read, and its
    answer goes back to the first model, which writes the script."""
    viewer = SimpleNamespace(
        probe=lambda *a: {"cell": 0, "lon": 1, "lat": 2, "value": 271.25})
    first = model(say("", ("value_at", {"var": "t", "lon": 1, "lat": 2})),
                  say("", ("ask_advisor", {"question": "which field is it?"})),
                  say("var = v"))
    advisor = model(say("Take the northward wind."))
    cfg = configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}")
    got = ask(cfg, viewer=viewer)
    assert got["state"]["var"] == "v" and "by" not in got
    for part in ("which field is it?", "271.25", REQUEST):
        assert part in advisor.heard()
    assert "Take the northward wind." in tool_results(first.asked[2])[-1]


def test_the_advisor_is_asked_at_most_twice_a_run(model, tmp_path):
    first = model(*[say("", ("ask_advisor", {"question": f"and {n}?"})) for n in range(4)],
                  say("var = u"))
    advisor = model(say("Try u."))
    ask(configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}"))
    assert len(advisor.asked) == 2


def test_the_same_refusal_twice_brings_in_the_advisor(model, tmp_path):
    """Small models seldom ask by themselves."""
    again = say("", ("check_script", {"script": BAD}))
    first = model(again, again, say("var = u"))
    advisor = model(say("Write var = u"))
    ask(configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}"))
    assert len(advisor.asked) == 1
    assert "Write var = u" in tool_results(first.asked[2])[-1]


def test_the_advisor_writes_the_script_after_two_refusals(model, tmp_path):
    """The answer says who wrote it, and the advisor saw both refused scripts."""
    first, advisor = model(say(BAD), say(WORSE)), model(say("var = v"))
    got = ask(configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}"))
    assert (got["by"], got["state"]["var"]) == ("big", "v")
    assert len(first.asked) == 2 and len(advisor.asked) == 1
    assert BAD in advisor.heard() and WORSE in advisor.heard()


def test_the_advisors_script_is_checked_too(model, tmp_path):
    """When it is refused as well, the first model's refusal stands."""
    first, advisor = model(say(BAD)), model(say(WORSE))
    cfg = configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}")
    with pytest.raises(ncchat.ChatError) as error:
        ask(cfg)
    assert error.value.kind == "refused"
    assert WORSE.split()[-1] not in str(error.value)


def test_the_advisor_is_not_asked_when_one_retry_is_enough(model, tmp_path):
    """With a cloud advisor the request leaves the machine, so only when needed."""
    first, advisor = model(say(BAD), say("var = u")), model(say("var = v"))
    got = ask(configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}"))
    assert got["state"]["var"] == "u"
    assert advisor.asked == []


def test_an_advisor_that_fails_does_not_fail_the_request(model, tmp_path):
    first = model(say("", ("ask_advisor", {"question": "how?"})), say("var = u"))
    advisor = model((500, {}, {"error": "out of order"}))
    cfg = configured(tmp_path, first, "advisor = big", f"advisor_url = {advisor.url}")
    assert ask(cfg)["state"]["var"] == "u"
    assert advisor.asked
    assert tool_results(first.asked[1])[-1].startswith("error: ")


# ----------------------------------------------------- the server and the log

def test_a_busy_server_is_asked_again_twice_at_most(model, tmp_path):
    busy = (503, {}, {"error": "busy"})
    recovers, stays_busy = model(busy, busy, say("var = u")), model(busy)
    assert ask(configured(tmp_path, recovers))["state"]["var"] == "u"
    with pytest.raises(ncchat.ChatError) as error:
        ask(configured(tmp_path, stays_busy))
    assert error.value.kind == "server"
    assert len(stays_busy.asked) == 3


def test_the_context_grows_with_the_request(model, tmp_path):
    """Ollama cuts a prompt longer than its context without an error, so the
    context asked for holds the prompt (at three characters a token) and more."""
    field = ERA5["variables"][0]
    wide = {**ERA5, "variables": [{**field, "name": f"field_{n}"} for n in range(600)]}
    first = model(say("# no"))
    with pytest.raises(ncchat.ChatError):
        ask(configured(tmp_path, first), meta=wide)
    body = first.asked[0].body
    prompt = sum(len(m["content"]) for m in body["messages"])
    assert body["options"]["num_ctx"] > prompt / 3 > 8192


def test_a_request_is_one_private_line_in_the_log(model, tmp_path):
    """Each reply and what became of it, for this user to read and no other."""
    first = model(say(BAD), say("var = u"))
    ask(configured(tmp_path, first, "agent = off"))
    path = tmp_path / "chat.jsonl"
    (line,) = path.read_text().splitlines()
    record = json.loads(line)
    assert record["request"] == REQUEST
    assert [r["reply"] for r in record["rounds"]] == [BAD, "var = u"]
    assert record["rounds"][0]["refused"] and record["script"].strip() == "var = u"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_request_read_by_code_is_in_the_log(model, tmp_path):
    """Every request is written down, not only those a model answered."""
    cfg = configured(tmp_path, model(say("# not asked")))
    assert ask(cfg, "temperature at 850 hPa")["parsed"]
    path = tmp_path / "chat.jsonl"
    assert path.exists() and "temperature at 850 hPa" in path.read_text()


def test_a_reply_that_cannot_be_logged_is_still_an_answer(model, tmp_path):
    """Half of an emoji is valid JSON but not valid UTF-8. A log that cannot be
    written is not a reason to refuse the request."""
    first = model(say("# done \ud83d\nvar = u"))
    assert ask(configured(tmp_path, first))["state"]["var"] == "u"


def test_a_model_that_thinks_too_long_is_asked_again_without(model, tmp_path):
    def slow():
        threading.Event().wait(1.0)     # time.sleep is stubbed out here
        return say("var = u")

    first = model(slow, say("var = v"))
    cfg = configured(tmp_path, first, "think = on", "think_limit = 0.3", "agent = off")
    assert ask(cfg)["state"]["var"] == "v"
    assert [a.body["think"] for a in first.asked] == [True, False]
    assert cfg["think"] == "on"              # the next request thinks again
