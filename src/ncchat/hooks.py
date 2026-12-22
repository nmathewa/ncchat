"""Hooks: what code can know, taken out of the model's hands.

A hook is one small, named piece with up to two parts:

- `facts`: lines added to what the model is told before it answers, when the
  request is one the hook knows ("the middle of the view is lon 135, lat 5");
- `check`: a refusal of a script the model wrote that the viewer's reader would
  accept but that is wrong ("t is already in degC: do not subtract 273.15"). A
  refusal goes back to the model with its reason, as any other does.

Facts join a section of the message, `"view"` or `"levels"`. Standard library
only, and nothing here evaluates what a model wrote: a check reads the state the
viewer's own reader already made of the script.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from ._host import script as _script


@dataclass(frozen=True)
class Hook:
    name: str
    section: str = ""
    facts: Callable[[dict], list[str]] | None = None
    check: Callable[[dict, dict], None] | None = None


# ---------------------------------------------------------------- units

def units_of(field: dict) -> str:
    """The units a field is in: its own `units`, else the [brackets] ending its label."""
    units = field.get("units") or ""
    if not units:
        hit = re.search(r"\[([^\]]+)\]\s*$", field.get("label") or "")
        units = hit[1] if hit else ""
    return units.strip()


def temperature_kind(units: str) -> str:
    """"k" for kelvin, "c" for degrees Celsius, "" for anything else."""
    plain = re.sub(r"[\s_°]|degrees?", "", units.lower())
    return "c" if plain in ("c", "celsius", "degc", "degreec") else \
        "k" if plain in ("k", "kelvin") else ""


_CELSIUS_SAID = re.compile(r"\b(celsius|centigrade|degc|deg c)\b|°c\b|\bin c\b")
_KELVIN_OFFSET = re.compile(r"(?<![\d.])273(?:\.15)?(?!\.?\d)")


def _celsius_facts(ctx: dict) -> list[str]:
    """Celsius is the field minus 273.15 only for a field in K."""
    text, meta, shown = ctx["text"], ctx["meta"], ctx.get("shown")
    if not _CELSIUS_SAID.search(text.lower()):
        return []
    fields = {v["name"]: v for v in meta.get("variables", [])}
    named = [n for n in re.findall(r"[A-Za-z_]\w*", text) if n in fields] \
        or ([shown] if shown in fields else list(fields))
    kinds = {temperature_kind(units_of(fields[n])) for n in named} - {""}
    if kinds == {"k"}:
        return ["  Celsius is the field minus 273.15, for a field in K: "
                "`var = <field> - 273.15`, and any range is then in °C"]
    if kinds == {"c"}:
        return ["  The field is already in °C: use it as it is, subtract nothing"]
    return []


def _celsius_check(state: dict, meta: dict) -> None:
    """A model's script that subtracts 273.15 from a field already in degrees
    Celsius draws a map of nonsense, and the reader accepts it."""
    expr = state.get("var") or ""
    if not _KELVIN_OFFSET.search(expr):
        return
    fields = {v["name"]: v for v in meta.get("variables", [])}
    for name in re.findall(r"[A-Za-z_]\w*", expr):
        if name in fields and temperature_kind(units_of(fields[name])) == "c":
            raise _script.ScriptError(
                f"{name} is already in {units_of(fields[name])}: use it as it is, "
                f"without 273.15")


# ----------------------------------------------------------- the view's centre

#: "the centre of the scene": the middle of the view on screen, not of the file.
_CENTRE_SAID = re.compile(
    r"\b(?:cent(?:re|er)|middle|mid-?point)\s+of\s+(?:the\s+|this\s+)?(?:scene|view|"
    r"screen|map|plot|figure|picture|image|box|window|domain)\b|"
    r"\b(?:scene|view|map|plot|screen|box)\s+cent(?:re|er)\b", re.I)


def _centre_facts(ctx: dict) -> list[str]:
    text, meta, current = ctx["text"], ctx["meta"], ctx.get("current") or ""
    if not _CENTRE_SAID.search(text):
        return []
    box = None
    try:
        box = _script.resolve(_script.parse(current), meta).get("region") \
            if current.strip() else None
    except _script.ScriptError:
        pass
    box = box if isinstance(box, (list, tuple)) and len(box) == 4 else meta.get("home")
    if not (box and len(box) == 4):
        return []
    w, e, so, no = (float(x) for x in box)
    lon = (w + e) / 2                    # a view never crosses the dateline
    lat = (so + no) / 2
    return [f"  the centre of the view on screen is lon={lon:g}, lat={lat:g}: for a "
            f"point at the centre, write these numbers, as in "
            f"profile(<field>, lon={lon:g}, lat={lat:g})"]


# -------------------------------------------------------------- surface level

#: A level asked for as "the surface": the one nearest the ground, which on a
#: pressure axis is its largest value, wherever the file lists it.
_SURFACE_SAID = re.compile(
    r"\b(?:surface|ground|bottom|lowest|first)[ -](?:level|layer)\b|"
    r"\b(?:lowest|bottom)\s+(?:model\s+|pressure\s+)?(?:level|layer)\b", re.I)


def _surface_facts(ctx: dict) -> list[str]:
    if not _SURFACE_SAID.search(ctx["text"]):
        return []
    for (dim, _units), v in (ctx.get("owners") or {}).items():
        values = v["level_values"]
        i = max(range(len(values)), key=lambda k: values[k])
        return [f'  "surface level" is the level nearest the ground, the highest '
                f"pressure on {dim}: <field>.isel({dim}={i}) "
                f"({values[i]:g} {v.get('level_units')}); do not assume it "
                f"is 1000 hPa or the first listed"]
    return []


HOOKS = (
    Hook("celsius", "view", _celsius_facts, _celsius_check),
    Hook("centre-of-view", "view", _centre_facts),
    Hook("surface-level", "levels", _surface_facts),
)


def facts(section: str, **ctx) -> list[str]:
    """The lines every hook of `section` has for this request."""
    out: list[str] = []
    for hook in HOOKS:
        if hook.section == section and hook.facts:
            out += hook.facts(ctx)
    return out


def check(state: dict, meta: dict) -> None:
    """Raises `ScriptError` where a hook finds the model's script wrong."""
    for hook in HOOKS:
        if hook.check:
            hook.check(state, meta)
