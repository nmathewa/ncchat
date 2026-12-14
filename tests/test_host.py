"""Which viewer's script language, gazetteer and transcript the chat uses."""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

from ncchat import _host


@pytest.mark.parametrize("loaded, installed, want", [
    (("gmpas", "ncvista"), ("gmpas", "ncvista"), "gmpas"),     # gmpas view, lat/lon file
    (("ncvista",), ("gmpas", "ncvista"), "ncvista"),           # vista, beside gmpas
    (("ncvista",), ("ncvista",), "ncvista"),
    ((), ("gmpas", "ncvista"), "gmpas"),
    ((), ("ncvista",), "ncvista"),
])
def test_the_running_viewer_is_the_one_used(monkeypatch, loaded, installed, want):
    for name in _host._HOSTS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    for name in loaded:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name: object() if name in installed else None)
    assert _host._pick() == want


def test_with_no_viewer_or_an_old_one_the_message_says_what_to_install(monkeypatch):
    for name in _host._HOSTS:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match="pip install gmpas, or pip install ncvista"):
        _host._pick()
    monkeypatch.setitem(sys.modules, "ncvista", types.ModuleType("ncvista"))
    with pytest.raises(ImportError, match="too old for ncchat"):
        _host._load("ncvista")
