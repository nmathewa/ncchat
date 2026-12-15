"""Which viewer the chat takes its script language from."""

from types import SimpleNamespace

from ncchat import _host


def test_the_viewer_is_the_one_that_is_running(monkeypatch):
    """A loaded viewer before an installed one, and gmpas before ncvista."""
    both = ["gmpas", "ncvista"]
    for loaded, installed, viewer in ((both, both, "gmpas"), (["ncvista"], both, "ncvista"),
                                      ([], both, "gmpas"), ([], ["ncvista"], "ncvista")):
        there = dict.fromkeys(installed)
        monkeypatch.setattr(_host, "sys", SimpleNamespace(modules=dict.fromkeys(loaded)))
        monkeypatch.setattr(_host, "importlib", SimpleNamespace(util=SimpleNamespace(
            find_spec=lambda name, there=there: name if name in there else None)))
        assert _host._pick() == viewer, f"loaded: {loaded}, installed: {installed}"
