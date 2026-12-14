"""The viewer this chat runs in: gmpas, or ncvista on its own.

Each viewer carries its own script language, gazetteer and transcript, and
its page runs what this package writes, so all three come from the viewer
that is running, as one set. `gmpas` has always loaded itself by the time it
loads an add-on, and `vista` never loads gmpas, so a loaded gmpas is the
viewer even when ncvista is loaded too (its lat/lon files). With neither
loaded -- a test, a notebook -- it is gmpas if installed, else ncvista.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys

_HOSTS = ("gmpas", "ncvista")


def _pick() -> str:
    for name in _HOSTS:
        if name in sys.modules:
            return name
    for name in _HOSTS:
        if importlib.util.find_spec(name) is not None:
            return name
    raise ImportError("ncchat needs a viewer: pip install gmpas, or pip install ncvista")


def _load(name: str) -> tuple:
    if name == "gmpas":
        return tuple(importlib.import_module(f"gmpas.{part}")
                     for part in ("script", "places", "transcript"))
    top = importlib.import_module(name)
    try:
        return top.script, top.places, top.transcript
    except AttributeError:
        raise ImportError("this ncvista is too old for ncchat: it needs 0.12.0 or "
                          "later") from None


#: the viewer's package name
NAME = _pick()
script, places, transcript = _load(NAME)
