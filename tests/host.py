"""The viewer under test, so the suite runs beside gmpas or ncvista alone."""

import importlib

from ncchat import _host


def module(name: str):
    """A module of the viewer by name; ncvista keeps its own in `_base`."""
    base = "gmpas" if _host.NAME == "gmpas" else "ncvista._base"
    return importlib.import_module(f"{base}.{name}")
