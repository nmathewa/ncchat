"""Replies code can give with no model, besides what parse.py reads whole:
undoing the last request, saying what cannot be done, going to where a field
is largest or smallest, and asking which was meant when two things fit.

Each answers only a request it reads whole, and returns None otherwise, so the
request goes on to be read elsewhere. A script made here is checked by the
caller, as every script is.
"""

from __future__ import annotations

import re

from . import parse
from ._host import places

_POLITE = r"(?:(?:please|could you|can you|hmm|ok(?:ay)?|now),?\s+)*"
_END = r"(?:\s+(?:please|thanks|thank you))?\s*[.?!]*"

_UNDO = re.compile(
    _POLITE + r"(?:undo(?: that| it| the last(?: change| one)?)?|go back"
    r"(?: to (?:the )?(?:previous|last)(?: view| one| map)?)?)" + _END, re.I)


def undo(text: str, current: str, history) -> str | None:
    """The view as it was before the last request: the history must say what
    that view was (the page sends it as "view")."""
    if not _UNDO.fullmatch(text) or not isinstance(history, list):
        return None
    before = next((h["view"] for h in reversed(history)
                   if isinstance(h, dict) and isinstance(h.get("view"), str)
                   and h["view"].strip() and h["view"].strip() != current.strip()), None)
    if before is None:
        return None

    def keys(script):
        return set(re.findall(r"^\s*([a-z0-9]+)\s*=", script, re.M))

    # a script changes only what it names: a setting made since is cleared
    cleared = sorted(keys(current) - keys(before))
    return before.strip() + "\n" + "".join(f"{key} =\n" for key in cleared)


_CANNOT = (
    (r"(?:save|export|download)(?: (?:this|it|that|the (?:map|plot|figure|picture)))?"
     r"(?: (?:as|to) (?:a |an )?(?:png|jpe?g|pdf|image|picture|file))?"
     r"(?: for my (?:slides|paper|talk|report))?",
     "Saving is done with the page's export buttons, not from the chat."),
    (r"(?:(?:make|create|show)(?: me)?(?: an?| the)? )?(?:animation|animate|movie|gif)"
     r"(?: .+)?",
     "Animating is done with the page's export buttons, not from the chat."),
    (r"(?:(?:show|plot|draw)(?: me)? )?(?:the |a )?(?:zonal|meridional)[ -](?:mean|average)"
     r"(?: (?:of )?[\w ]+)?",
     "A zonal or meridional mean is not possible yet."),
    (r"(?:(?:show|plot|draw)(?: me)? )?(?:the |a )?(?:linear )?trend(?: (?:of|in) [\w ]+)?",
     "A trend is not possible yet."),
)


def cannot(text: str) -> str | None:
    """What to say to a request that is only for something there is not."""
    for pattern, said in _CANNOT:
        if re.fullmatch(_POLITE + pattern + _END, text, re.I):
            return said
    return None


_EXTREMES = {"warmest": "max", "hottest": "max", "coldest": "min", "highest": "max",
             "lowest": "min", "largest": "max", "smallest": "min", "maximum": "max",
             "minimum": "min", "strongest": "max", "deepest": "max"}

_GO_TO = re.compile(
    _POLITE + r"(?:zoom(?: in)?|go|take me|centre|center)(?: in)? (?:to|on) (?:the )?"
    r"(?P<word>" + "|".join(_EXTREMES) + r")"
    r"(?: (?P<before>[\w ]+?))??(?: (?:spot|place|point|value))?"
    r"(?: (?:of|in) (?:the )?(?P<after>[\w ]+?))?" + _END, re.I)


def go_to(text: str, meta: dict, current: str, shown, viewer) -> str | None:
    """"zoom to the warmest spot": the place is read from the file, marked and
    framed. None where the field is not certain or the viewer reads no extremes."""
    hit = _GO_TO.fullmatch(text)
    if not hit or not callable(getattr(viewer, "extreme", None)) or not meta.get("home"):
        return None
    word, said = hit["word"].lower(), (hit["before"] or hit["after"] or "").strip()
    if hit["before"] and hit["after"]:
        return None
    fields = {v["name"]: v for v in meta.get("variables", [])}
    name = parse.best_field(parse._norm(said), meta) if said else shown
    if name not in fields:
        return None
    units = (fields[name].get("units") or "").strip()
    if word in ("warmest", "hottest", "coldest") and units not in ("K", "degC", "°C", "C"):
        return None

    def set_to(key):
        found = re.search(rf"^{key}\s*=\s*(\d+)\s*$", current or "", re.M)
        return int(found[1]) if found else 0

    level = set_to("level") if set_to("level") < fields[name].get("levels", 1) else 0
    what = _EXTREMES[word]
    try:
        got = viewer.extreme(name, set_to("time"), level,
                             [float(x) for x in meta["home"]], what)
        lon, lat, value = float(got["lon"]), float(got["lat"]), float(got["value"])
    except (KeyError, TypeError, ValueError):
        return None
    box = (lon - 10, lon + 10, max(-90.0, lat - 10), min(90.0, lat + 10))
    first = "" if name == shown else f"var = {name}\n"
    return (f"{first}view(region=({', '.join(f'{v:g}' for v in box)}))\n"
            f"mark(lon={lon:g}, lat={lat:g})\n"
            f"# the {'largest' if what == 'max' else 'smallest'} {name} is "
            f"{value:.6g} {units}".rstrip() + f" at {lon:g}, {lat:g}\n")


def _fitting(span: str, meta: dict) -> list[dict]:
    """Every field whose label holds all of `span`'s words."""
    want = parse._words(span)
    out = []
    for v in meta.get("variables", []):
        label = parse._words(parse._norm(v.get("label", "")))
        if label and all(w in label for w in want):
            out.append(v)
    return out


def choices(text: str, meta: dict, read) -> tuple[str, list[dict]] | None:
    """(the question, [{"label", "script"}]) when the request is clear but for
    one word that fits several fields, or one name that fits several places.
    `read` turns a request into a checked script, or None: a choice is offered
    only where every one of them can be read whole."""
    low = text.lower()
    for name, found in places.find(text):
        if len(found) > 1:
            offered = [{"label": label,
                        "script": read(re.sub(re.escape(name), label.split(" (")[0], text,
                                              flags=re.I))}
                       for _, label in found[:4]]
            if all(c["script"] for c in offered) and \
                    len({c["script"] for c in offered}) == len(offered):
                return "Which place?", offered
            return None
    words = re.findall(r"[a-z0-9]+", low)
    skip = parse.STOP
    settled: set[int] = set()            # words that already name one field
    for size in range(min(5, len(words)), 0, -1):
        for i in range(len(words) - size + 1):
            run = words[i:i + size]
            span = " ".join(run)
            at = set(range(i, i + size))
            if run[0] in skip or run[-1] in skip or span not in low or at & settled:
                continue
            if parse.best_field(span, meta):
                settled |= at
                continue
            fit = _fitting(span, meta)
            if not 2 <= len(fit) <= 5:
                continue
            offered = [{"label": f"{v['name']}: {v.get('label') or v['name']}",
                        "script": read(re.sub(rf"\b{re.escape(span)}\b", v["name"], low,
                                              count=1))} for v in fit]
            if all(c["script"] for c in offered):
                return f'Which "{span}"?', offered
    return None
