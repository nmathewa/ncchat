"""The way of a request, in order: text that is a script already, text that
code can read, then the model. Here a function stands in for the model."""

import copy
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

import ncchat
from ncchat import direct, page

FILES = json.loads(Path(__file__).with_name("chat_eval_meta.json").read_text())
ERA5 = FILES["era5"]
#: the same file with its level axis in Pa
IN_PA = copy.deepcopy(ERA5)
for _field in IN_PA["variables"]:
    _field["level_values"] = [100 * p for p in _field["level_values"]]
    _field["level_units"] = "Pa"
LEVEL_850 = ERA5["variables"][0]["level_values"].index(850)
#: words no code can place, so the model is asked
REQUEST = "surprise me with something pretty"
VIEW = "var = t\ntime = 1\nlevel = 0\n"
CFG = {"url": "http://model.test", "model": "small", "timeout": 1.0, "agent": True,
       "log": "off"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A stand-in is asked the one-shot way, so nothing may open a connection."""
    def refuse(req, *args, **kw):
        raise AssertionError("a request left for " + req.full_url)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)


class Replies:
    """A model that gives these replies in order and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def __call__(self, cfg, messages):
        self.sent.append([dict(m) for m in messages])
        return self.replies.pop(0)


def ask(text, *replies, meta=ERA5, view=VIEW, **kw):
    """The answer, and the stand-in that was (or was not) asked."""
    model = Replies(*replies)
    return ncchat.ask(text, meta, view, cfg=CFG, post=model, **kw), model


# --------------------------------------------------------- without the model

def test_text_that_is_a_script_is_applied_as_written():
    got, model = ask('shade(u, cmap="plasma")')
    assert got["direct"] and not got.get("parsed")
    assert got["script"].strip() == 'shade(u, cmap="plasma")'
    assert (got["state"]["var"], got["state"]["cmap"]) == ("u", "plasma")
    assert not model.sent


def test_a_plain_request_is_read_by_code():
    """Also on a file whose levels are in Pa, for a level named in hPa."""
    got, model = ask("temperature at 850 hPa", meta=IN_PA)
    assert got["parsed"] and not model.sent
    assert (got["state"]["var"], got["state"]["level"]) == ("t", LEVEL_850)


def test_a_request_code_cannot_be_sure_of_goes_to_the_model():
    """A word it cannot place or a second reading: a wrong answer is worse
    than handing on."""
    for text in ("temperature but not at 850 hPa", "no temperature", "mean temperature",
                 "temperature at 850 and 500 hPa", "temperature at 840 hPa",
                 "temperature over Japan and India", "Georgia",
                 "temperature and wind speed", "undo"):
        with pytest.raises(ncchat.ChatError, match="over to me"):
            got, _ = ask(text, "# over to me")
            pytest.fail(f"{text!r} was answered by code: {got['script']!r}")


def test_two_times_in_a_request_are_not_read_as_one():
    """Code hands on whenever two readings fit."""
    for text in ("temperature at 2:00 and 3:00", "first and last time step"):
        with pytest.raises(ncchat.ChatError, match="over to me"):
            got, _ = ask(text, "# over to me")
            pytest.fail(f"{text!r} was answered by code: {got['script']!r}")


def test_a_projection_the_viewer_lacks_is_not_passed_over():
    """Every content word must be accounted for, and this one was not met."""
    assert "Mollweide" not in ERA5["projections"]
    with pytest.raises(ncchat.ChatError, match="over to me"):
        got, _ = ask("temperature in mollweide", "# over to me")
        pytest.fail(f"answered by code without the projection: {got['script']!r}")


def test_without_a_model_plain_requests_still_work(tmp_path, monkeypatch):
    """And for the rest the user is told what was not understood."""
    monkeypatch.setenv("GMPAS_CHAT_CONFIG", str(tmp_path / "chat.conf"))
    viewer = SimpleNamespace(describe=lambda: ERA5)
    status, answer = page.get("/api/chat", {"text": "temperature at 850 hPa"}, viewer)
    assert status == 200 and answer["state"]["var"] == "t"
    status, answer = page.get("/api/chat", {"text": "temperature frobnicated"}, viewer)
    assert (status, answer["kind"]) == (400, "said")
    assert "frobnicated" in answer["error"]


# ------------------------------------------------------------ with the model

def test_a_script_refused_twice_ends_the_request():
    """One refusal is sent back with its reason; a second one is the end."""
    model = Replies("var = nosuchfield", "var = norsuchafield", "var = u")
    with pytest.raises(ncchat.ChatError) as error:
        ncchat.ask(REQUEST, ERA5, VIEW, cfg=CFG, post=model)
    assert error.value.kind == "refused"
    assert len(model.sent) == 2
    assert "nosuchfield" in model.sent[1][-1]["content"]


def test_a_nudge_does_not_use_up_the_retry():
    """A reply that only says what it will do is nudged, and a script refused
    after that still gets its second try."""
    got, model = ask(REQUEST, "I will draw the zonal wind for you.", "var = nosuchfield",
                     "var = u")
    assert got["state"]["var"] == "u"
    assert len(model.sent) == 3


def test_a_reply_that_only_describes_is_nudged_once():
    """A second such reply ends the request with the model's own words."""
    model = Replies("I will draw it for you.", "I shall now draw it.", "var = u")
    with pytest.raises(ncchat.ChatError, match="I shall now draw it") as error:
        ncchat.ask(REQUEST, ERA5, VIEW, cfg=CFG, post=model)
    assert error.value.kind == "said"
    assert len(model.sent) == 2


def test_what_the_model_writes_is_never_evaluated(tmp_path):
    """Its reply is text for the viewer's checker, whatever it holds."""
    mark = tmp_path / "ran"
    code = f"__import__('pathlib').Path({str(mark)!r}).touch()"
    for reply in (code, f"var = {code}", f"shade({code})", f"shade(t, cmap={code})",
                  f"x = {code}\nshade(t)", f"shade(t.isel(time={code}))",
                  f"```python\nimport os\nshade(t, vmin={code})\n```"):
        with pytest.raises(ncchat.ChatError):
            ask(REQUEST, reply, reply)
        assert not mark.exists(), reply


def test_a_level_named_in_words_reaches_the_model_in_the_files_units():
    """So that it copies a value instead of working one out."""
    _, model = ask("surprise me at 850 hPa", "var = u", meta=IN_PA)
    said = model.sent[0][-1]["content"]
    assert "=85000)" in said and "=850)" not in said


def test_a_file_with_little_in_it_can_be_asked_about():
    """No fields, no levels, no step labels, no area: the model is told what
    there is and its words reach the user."""
    bare = {"name": "q", "levels": 1}
    for meta in ({}, {"variables": [], "labels": [], "steps": 0},
                 {"variables": [bare], "labels": ["x"], "steps": 1},
                 {"variables": [{**bare, "levels": 3, "level_values": None}]}):
        try:
            ask("mean wind speed at one hour of the day at 850 hPa", "# not in this file",
                meta=meta)
        except ncchat.ChatError as exc:
            assert (exc.kind, str(exc)) == ("said", "not in this file"), meta
        else:
            pytest.fail(f"an answer from {meta}")


def test_the_prompt_names_a_hovmollers_options_and_other_files_only_where_they_work():
    """Both forms are the viewer's: what the prompt shows, its checker must read."""
    two = {**ERA5, "ident": "a", "dataset_num": 1,
           "dataset_rows": [{"num": 1, "id": "a", "file": "one.nc"},
                            {"num": 2, "id": "b", "file": "two.nc"}],
           "dataset_info": {i: {"num": n, "file": f, "spatial": ["t"], "levels": {},
                                "steps": 1, "labels": ["x"]}
                            for i, n, f in (("a", 1, "one.nc"), ("b", 2, "two.nc"))}}
    one, both = ncchat.system_prompt(ERA5), ncchat.system_prompt(two)
    assert "b.t2m" not in one
    assert "b.t2m" in both and "[d=2]" in both and "two.nc" in both
    if getattr(ncchat._script, "_HOV_KEYS", None):       # a viewer that reads them
        for line in ("contourf(b.t)", "contourf(t[d=2])"):
            _, state = ncchat._script.read(line + "\ncoastlines()", two, "t")
            assert state["layers"]["layers"][0]["file"] in ("b", "__d2")
    if not getattr(ncchat._script, "_HOV_KEYS", None):
        assert "band=" not in one
        return
    assert "band=" in one
    meta = copy.deepcopy(ERA5)
    for field in meta["variables"]:
        field["kinds"] = [*field["kinds"], "hovmoller"]
    example = "hovmoller(t, band=(-15, 15), lons=(120, 180), steps=(0, 1))"
    _, state = ncchat._script.read(example, meta, "t")
    assert state["hov"]["band"] == [-15, 15]


def test_a_level_written_as_its_value_is_read_as_one():
    levels = [1000.0, 850.0, 500.0, 250.0]
    meta = {"variables": [{"name": "t", "levels": 4, "level_values": levels,
                           "level_units": "hPa", "dim": "plev"}]}
    assert "level = 500 hPa" in ncchat._by_value("var = t\nlevel = 500", meta, None)
    assert "level = 850 hPa" in ncchat._by_value("level = 850", meta, "t")
    for left in ("level = 2", "level = 700", "# level = 500"):
        assert ncchat._by_value(left, meta, "t") == left


def test_beside_a_place_is_not_the_place():
    said = ncchat._named_places("sea ice north of japan")
    assert "beyond the north edge of Japan" in said and 'view(region="japan")' not in said
    assert 'view(region="japan")' in ncchat._named_places("snow in the north of japan")


def test_a_files_attributes_are_told_only_where_it_has_them():
    plain = {"variables": [{"name": "rain", "label": "rain [mm]"}]}
    assert "About this file" not in ncchat.system_prompt(plain)
    said = copy.deepcopy(plain) | {"attrs": {"title": "gauge\nanalysis", "history": "x"}}
    said["variables"][0]["cell_methods"] = "time: sum"
    for text in (ncchat.system_prompt(said), ncchat._describe_file(said)):
        assert "title: gauge analysis" in text and "cell_methods: time: sum" in text
        assert "history" not in text.split("cell_methods")[0].split("About this file")[1]


def test_words_are_handed_over_as_script_lines_only_when_they_settle_them():
    meta = {"projections": ["Orthographic", "LambertConformal"], "variables": [
        {"name": "h", "label": "boundary layer height [m]"},
        {"name": "a", "label": "air temperature [K]"},
        {"name": "b", "label": "dew point temperature [K]"}]}
    assert "field h" in ncchat._named_fields("plot the boundary layer height", meta)
    assert not ncchat._named_fields("plot the temperature", meta)     # two fit
    ground = {"variables": [{"name": "g", "label": "ground heat"}]}
    assert not ncchat._named_fields("show it around there", ground)
    said = ncchat._named_view("20W-10E, 5-25N in celsius, lambert", meta)
    for line in ("view(region=(-20, 10, 5, 25))", "273.15", 'proj="LambertConformal"'):
        assert line in said
    assert "vmin = 2 and vmax = 8" in ncchat._named_view("range 2 to 8", meta)
    assert not ncchat._named_view("at 500 hPa for step 3", meta)


def test_undo_and_what_cannot_be_done_need_no_model():
    before, after = "var = t\nlevel = 0\n", "var = t\nlevel = 0\ncmap = magma\n"
    said = direct.undo("undo that", after, [{"request": "magma", "view": before}])
    assert said == before + "cmap =\n"
    assert direct.undo("undo the colours", after, [{"view": before}]) is None
    assert "export" in direct.cannot("save this as a png")
    assert direct.cannot("save the whales on a map") is None
    assert "export" in direct.cannot("animate the wind through time")
    assert direct.cannot("the animal range of snow") is None


def test_going_to_the_warmest_place_reads_the_file_not_a_model():
    meta = {"home": [0, 100, -50, 50], "variables": [
        {"name": "t", "label": "temperature [K]", "units": "K"}]}
    viewer = SimpleNamespace(extreme=lambda *a: {"lon": 40, "lat": 10, "value": 310})
    said = direct.go_to("zoom to the warmest spot", meta, "var = t", "t", viewer)
    assert "view(region=(30, 50, 0, 20))" in said and "mark(lon=40, lat=10)" in said
    assert direct.go_to("zoom to the warmest spot and add winds", meta, "", "t",
                        viewer) is None


def test_a_word_that_fits_two_fields_is_asked_about():
    meta = {"variables": [{"name": "a", "label": "air temperature [K]"},
                          {"name": "b", "label": "skin temperature [K]"}]}
    question, offered = direct.choices("show the temperature", meta,
                                       lambda said: f"var = {said.split()[-1]}")
    assert "temperature" in question
    assert [c["script"] for c in offered] == ["var = a", "var = b"]
    assert direct.choices("show the air temperature", meta, lambda said: said) is None


def test_the_toggle_keeps_local_requests_on_this_machine():
    cfg = {"provider": "ollama", "url": "http://127.0.0.1:11434", "model": "small",
           "advisor": "big:cloud", "timeout": 5.0, "agent": True}
    assert ncchat.modes(cfg) == ["auto", "local", "cloud"]
    assert "advisor" not in ncchat._in_mode(cfg, "local")
    assert ncchat._in_mode(cfg, "cloud")["model"] == "big:cloud"
    assert ncchat._in_mode(cfg, "auto") is cfg
    with pytest.raises(ncchat.ChatError):
        ncchat._in_mode(dict(cfg, url="https://example.com", advisor=""), "local")


IN_CELSIUS = copy.deepcopy(ERA5)
IN_CELSIUS["variables"][0] |= {"units": "degC", "label": "Temperature [degC]"}


def test_a_model_is_not_let_to_subtract_273_from_a_field_in_celsius():
    said = ncchat._named_view("sst in celsius", IN_CELSIUS, "t")
    assert "already in °C" in said and "273.15" not in said
    assert "273.15" in ncchat._named_view("temperature in celsius", ERA5, "t")
    assert not ncchat._named_view("temperature in celsius", {"variables": [{"name": "t"}]})
    # a model's script that does it is refused, and written again; a typed one is applied
    sent = []

    def model(cfg, messages):
        sent.append(messages[-1]["content"])
        return "shade(t.sel(pressure_level=925) - 273.15)" if len(sent) == 1 else \
            "shade(t.sel(pressure_level=925))"
    got = ncchat.ask(REQUEST, IN_CELSIUS, VIEW, cfg=dict(CFG, agent=False), post=model)
    assert got["script"].strip() == "shade(t.sel(pressure_level=925))"
    assert "already in degC" in sent[1]
    typed = ncchat.ask("shade(t.sel(pressure_level=925) - 273.15)", IN_CELSIUS, VIEW)
    assert "273.15" in typed["script"]


def test_the_surface_level_is_found_from_the_files_own_levels():
    said = ncchat._named_levels("mean temperature at the surface level", ERA5)
    assert "isel(pressure_level=0)" in said and "1000 hPa" in said
    upside = copy.deepcopy(ERA5)
    for field in upside["variables"]:
        field["level_values"] = field["level_values"][::-1]
    assert "isel(pressure_level=14)" in ncchat._named_levels("the lowest level", upside)
    assert not ncchat._named_levels("surface temperature", ERA5)


def test_the_centre_of_the_scene_is_the_centre_of_the_view_not_of_the_file():
    asked = "temperature sounding at the centre of the scene"
    zoomed = VIEW + "region = 125, 145, -5, 15\n"
    assert "lon=135, lat=5" in ncchat._named_view(asked, ERA5, "t", zoomed)
    assert "lon=147.5, lat=-2.5" in ncchat._named_view(asked, ERA5, "t", VIEW)
    assert "centre of the view" not in ncchat._named_view("centred on 150E, robinson", ERA5)
