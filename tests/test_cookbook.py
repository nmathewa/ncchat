"""The worked examples and the past mistakes that go with a request."""

import copy
import json
import re
import stat
from pathlib import Path

import pytest

import chat_eval
import ncchat
from ncchat import cookbook
from ncchat._host import script

FILES = json.loads(Path(__file__).with_name("chat_eval_meta.json").read_text())
ERA5 = FILES["era5"]
VIEW = "var = t\ntime = 0\nlevel = 0\n"


def accepted(text, meta) -> bool:
    try:
        script.read(text, meta, None)
    except script.ScriptError:
        return False
    return True


def lines_of(answer) -> str:
    return "\n".join(x for x in answer.splitlines() if not x.startswith("#"))


@pytest.fixture
def own(tmp_path):
    """Writes the user's own examples and gives the file."""
    def write(text):
        path = tmp_path / "cookbook.txt"
        path.write_text(text)
        return path
    return write


# -------------------------------------------------------------- the examples

def test_every_shipped_example_is_given_and_holds():
    """Asked for in its own words, an example is given for at least one of the
    two files, with a script that file's viewer accepts."""
    for example in cookbook.load():
        ask, found = example["asks"][0], False
        for name, meta in FILES.items():
            for got in cookbook.examples(ask, meta):
                code = lines_of(got["answer"])
                assert not code or accepted(code, meta), f"{ask!r} on {name}: {code}"
                found = found or got["ask"] == ask
        # MetPy may not be installed, and the example is then rightly not given
        assert found or "mpcalc" in example["script"], f"{ask!r} is never given"


def test_an_example_the_viewer_refuses_is_not_given(own):
    good = "? polka dots\nshade({x})\n"
    assert cookbook.examples("polka dots please", ERA5, own=own(good))
    bad = "? polka dots\npolkadots({x})\n"
    assert cookbook.examples("polka dots please", ERA5, own=own(bad)) == []


def test_a_plain_request_gets_no_example():
    """An example that only shares a word with the request would mislead."""
    for text in ("temperature", "wind speed over Africa", "plot sst", "a blue palette",
                 "geopotential at 500 hPa", "the last step", "zoom to Japan"):
        for name, meta in FILES.items():
            got = [e["ask"] for e in cookbook.examples(text, meta)]
            assert got == [], f"{text!r} on {name}"


def test_a_note_that_something_cannot_be_done_goes_once_it_can(own):
    """The line marked ! is one the viewer must still refuse."""
    still = "? polka dots\n! polkadots({x})\n# dots cannot be drawn\n"
    (got,) = cookbook.examples("polka dots please", ERA5, own=own(still))
    assert got["answer"] == "# dots cannot be drawn"
    now_possible = "? polka dots\n! shade({x})\n# dots cannot be drawn\n"
    assert cookbook.examples("polka dots please", ERA5, own=own(now_possible)) == []


def test_slots_are_filled_from_the_request_and_the_file(own):
    """The field asked about, a second one, the winds, and the level named, in
    the units of the file's own axis."""
    in_pa = copy.deepcopy(ERA5)
    for field in in_pa["variables"]:
        field["level_values"] = [100 * p for p in field["level_values"]]
        field["level_units"] = "Pa"
    path = own("? polka dots\nshade({x}.sel({dim}={p1}))\nvectors({u}, {v})\n")
    (got,) = cookbook.examples("polka dots of geopotential at 500 hPa", in_pa, own=path)
    assert got["answer"] == "shade(z.sel(pressure_level=50000))\nvectors(u, v)"


def test_no_example_repeats_a_question_of_the_evaluation():
    """What has been taught can no longer be tested."""
    def plain(text):
        return " ".join(re.findall(r"[a-z0-9.]+", text.lower()))

    asked = {plain(case["ask"]): case["id"] for case in chat_eval.CASES}
    for example in cookbook.load():
        for ask in example["asks"]:
            assert plain(ask) not in asked, f"{ask!r} is case {asked[plain(ask)]}"


# -------------------------------------------------------------- the mistakes

def request(tmp_path, text, *replies, **settings) -> str:
    """Ask with a stand-in for the model; what it was sent with the request."""
    replies, sent = list(replies), []

    def post(cfg, messages):
        sent.append(messages[-1]["content"])
        return replies.pop(0)

    cfg = {"url": "http://model.test", "model": "small", "timeout": 1.0,
           "log": str(tmp_path / "chat.jsonl"), **settings}
    ncchat.ask(text, ERA5, VIEW, cfg=cfg, post=post)
    return sent[0]


def test_a_mistake_is_written_once_and_given_back(tmp_path):
    """With the reason, and what was accepted in the end, to a request like it."""
    path = tmp_path / "chat-mistakes.md"
    for _ in range(2):
        request(tmp_path, "paint a fancy swirl", "var = nosuch | field", "var = u")
    text = path.read_text()
    assert len([x for x in text.splitlines() if "fancy swirl" in x]) == 1
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    sent = request(tmp_path, "paint the fancy swirl again", "var = v")
    assert "var = nosuch | field" in sent and "var = u" in sent
    assert "nosuch" not in request(tmp_path, "something else entirely", "var = v")


def test_a_mistake_the_viewer_now_takes_is_not_repeated(tmp_path):
    """Each row is checked again on this file before it is given back."""
    path = tmp_path / "chat-mistakes.md"
    request(tmp_path, "paint a fancy swirl", "var = nosuchfield", "var = u")
    assert len(cookbook.mistakes(path, "paint a fancy swirl", ERA5)) == 1
    refused = "| var = nosuchfield |"
    assert refused in path.read_text()
    path.write_text(path.read_text().replace(refused, "| var = v |"))
    assert cookbook.mistakes(path, "paint a fancy swirl", ERA5) == []


def test_a_mistakes_file_edited_by_hand_still_takes_new_rows(tmp_path):
    """Many editors leave no newline at the end; the next row must not be run
    into the last one."""
    path = tmp_path / "chat-mistakes.md"
    request(tmp_path, "paint a fancy swirl", "var = nosuchfield", "var = u")
    path.write_text(path.read_text().rstrip("\n"))
    request(tmp_path, "draw odd stripes", "var = norsuchafield", "var = u")
    for text in ("paint a fancy swirl", "draw odd stripes"):
        assert cookbook.mistakes(path, text, ERA5), f"the row of {text!r} is lost"


@pytest.mark.parametrize("off, example, mistake", [
    ({"examples": False}, False, True), ({"mistakes": False}, True, False),
    ({"log": "off"}, True, False)], ids=["examples", "mistakes", "log"])
def test_examples_and_mistakes_can_be_turned_off(tmp_path, monkeypatch, own, off,
                                                 example, mistake):
    """Each switch stops its own part and leaves the other; without a log no
    mistakes are kept either."""
    monkeypatch.setenv("GMPAS_CHAT_CONFIG", str(tmp_path / "chat.conf"))
    own("? paint a fancy swirl\nshade({x}, cmap=\"plasma\")\n")
    for text in ("paint a fancy swirl", "paint a fancy swirl again"):
        sent = request(tmp_path, text, "var = nosuchfield", "var = u", **off)
    assert ('cmap="plasma"' in sent) == example
    assert ("nosuchfield" in sent) == mistake
    assert (tmp_path / "chat-mistakes.md").exists() == mistake
