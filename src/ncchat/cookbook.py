"""What the model is taught with each request: a worked example, and the
mistakes already made. Nothing is trained; both are text added to the request.

**The cookbook** (`cookbook.txt`, and the user's own beside chat.conf) holds
requests and the scripts that meet them. The choice is made here, in code, by
the words a request shares with how an example is asked for, so it costs no
tokens: the best example, and a second only when it fits about as well. An
example is written with slots that are filled with the open file's own names,
and is given only when the viewer takes it for this file, so no field of
another file is ever shown. Most plain requests match none, and get none.

**The mistakes** (`chat-mistakes.md`, beside the chat's log) are the scripts
the checker refused: what was written, why it was refused, and what was then
accepted. They are written as they happen, once each, and given back with a
request like the one they came from -- after being checked again, so one that
the viewer has since learnt to take is never repeated. It is a Markdown table,
to be read, corrected or deleted by hand. Accepted is not the same as right:
an accepted script is shown as that, and never becomes an example by itself.
"""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path

from . import parse
from ._host import script as _script

#: An example is given when it shares this much of a way of asking for it.
THRESHOLD = 0.65
#: At least this much of it must be in the request: "wind speed" is not a way of
#: asking for "the maximum wind speed".
NEEDED = 0.6
#: A second one only when it fits about as well: a weak one distracts.
RUNNER_UP = 0.85
MAX_EXAMPLES = 2
MAX_MISTAKES = 3
#: How many of the newest mistakes are looked through.
KEPT = 300

_OWN = Path(__file__).with_name("cookbook.txt")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = parse.STOP | set(
    "how it is as at by its be are from this that there was what which do does did "
    "would like just only then now not no but or if so than one map use using "
    "another".split())
#: words for the same thing in a request about a map
_SAME = {"average": "mean", "averaged": "mean", "averages": "mean", "avg": "mean",
         "largest": "maximum", "highest": "maximum", "max": "maximum",
         "peak": "maximum", "strongest": "maximum", "smallest": "minimum",
         "lowest": "minimum", "min": "minimum", "weakest": "minimum",
         "minus": "difference", "gradient": "difference", "isotherm": "contour",
         "isoline": "contour", "arrow": "vector", "departure": "anomaly",
         "timestep": "step", "grey": "gray", "labelled": "label", "labeled": "label",
         "spot": "place", "location": "place", "where": "place", "pin": "mark"}


def _words(text: str) -> set[str]:
    out = set()
    for w in _WORD.findall(text.lower()):
        if w in _STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = _SAME.get(w, w[:-1])
        out.add(_SAME.get(w, w))
    return out


# -------------------------------------------------------------- the examples

def load(*paths) -> list[dict]:
    """The examples of these files: {"asks", "script", "note", "refused"}. A
    file that is not there has none."""
    out = []
    for path in paths or (_OWN,):
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for block in re.split(r"\n\s*\n", text):
            lines = [line.rstrip() for line in block.splitlines() if line.strip()]
            start = next((i for i, x in enumerate(lines) if x.startswith("?")), None)
            if start is None:
                continue                        # comments, or nothing
            ex = {"asks": [a.strip() for a in lines[start][1:].split("|") if a.strip()],
                  "script": [], "note": [], "refused": []}
            for line in lines[start + 1:]:
                kind = {"#": "note", "!": "refused"}.get(line[0], "script")
                ex[kind].append(line[1:].strip() if kind != "script" else line)
            if ex["asks"] and (ex["script"] or ex["note"]):
                out.append({k: v if k == "asks" else "\n".join(v)
                            for k, v in ex.items()})
    return out


def _weights(examples: list[dict]) -> dict[str, float]:
    """A word in few examples says more about which one is meant."""
    seen: dict[str, int] = {}
    for ex in examples:
        for w in set().union(*map(_words, ex["asks"])):
            seen[w] = seen.get(w, 0) + 1
    return {w: math.log(1 + len(examples) / n) for w, n in seen.items()}


def score(text: str, ask: str, weight: dict[str, float]) -> float:
    """0 to 1: how well `ask` fits `text`, rarer words counting more. It counts
    both ways: the words of `ask` that are missing from the request, and the
    words of the request that some example knows (those in `weight`) and `ask`
    lacks, so "contours with labels" is not taken for "one contour line"."""
    def heavy(words):
        return sum(weight.get(w, 1.0) for w in words)

    want, have = _words(ask), _words(text)
    if weight:
        have = {w for w in have if w in weight or w in want}
    both = heavy(want & have)
    if not both or both < NEEDED * heavy(want):
        return 0.0
    return 2 * both / (heavy(want) + heavy(have))


def _named(text: str, meta: dict) -> list[str]:
    """The fields a request names, in its order, the longest run of words first."""
    words = [w for w in parse._norm(text).split() if w not in parse.STOP]
    found: dict[int, str] = {}
    used: set[int] = set()
    for size in range(min(5, len(words)), 0, -1):
        for i in range(len(words) - size + 1):
            run = set(range(i, i + size))
            if run & used:
                continue
            name = parse.best_field(" ".join(words[i:i + size]), meta)
            if name:
                found[i] = name
                used |= run
    return list(dict.fromkeys(found[i] for i in sorted(found)))


def _slots(text: str, meta: dict, shown: str | None) -> dict[str, str]:
    """What each slot of an example is for this file and request; a slot the
    file has nothing for is left out, and an example that needs it is not given."""
    fields = {v["name"]: v for v in meta.get("variables", [])}
    named = _named(text, meta)
    out: dict[str, str] = {}
    x = next(iter(named), shown if shown in fields else next(iter(fields), None))
    if x is None:
        return out
    out["x"] = x
    levels = fields[x].get("levels", 1)
    y = next((n for n in [*named[1:], *fields] if n != x
              and fields[n].get("levels", 1) == levels), None)
    if y:
        out["y"] = y
    req = parse._Request(text, meta, "")
    for level in ((1.0, None) if levels > 1 else (None, 1.0)):
        pairs = parse._wind_pairs(req, level)
        if pairs:
            out["u"], out["v"] = pairs[0]
            break
    for name, v in fields.items():
        if v.get("level_values") and str(v.get("units", "")) == "K" \
                and re.match(r"(air )?temperature\b", str(v.get("label", "")), re.I):
            out["t"] = name
            break
    on = fields[x] if fields[x].get("level_values") else fields.get(out.get("t", ""), {})
    values = on.get("level_values") or []
    if len(values) > 1:
        out["dim"] = on.get("dim") or "level"
        said = [p for p in _pressures(text, on) if p in values]
        rest = [p for p in (values[len(values) // 3], values[0], values[-1])
                if p not in said]
        out["p1"], out["p2"] = (f"{p:g}" for p in (said + rest)[:2])
    hours = [h[1] for h in (re.match(r"\d+-\d+-\d+[ T](\d\d)", str(lab))
                            for lab in meta.get("labels") or []) if h]
    if hours:
        out["hour"] = str(int(hours[0]))
    home = meta.get("home")
    if home:
        out["lon"] = f"{(home[0] + home[1]) / 2:g}"
        out["lat"] = f"{(home[2] + home[3]) / 2:g}"
    return out


def _pressures(text: str, field: dict) -> list[float]:
    """The levels a request names by number, in the axis's own units."""
    by = 100.0 if str(field.get("level_units", "")).lower() == "pa" else 1.0
    return [float(n) * by for n in re.findall(r"(?<![\w.])\d{2,4}(?![\w.])", text)]


def _fill(text: str, slots: dict[str, str]) -> str | None:
    """`text` with its slots filled, or None when this file lacks one."""
    need = set(re.findall(r"\{(\w+)\}", text))
    if not need <= set(slots):
        return None
    return re.sub(r"\{(\w+)\}", lambda m: slots[m[1]], text)


def _takes(text: str, meta: dict, shown) -> bool:
    """Whether the viewer accepts this script for this file."""
    try:
        _script.read(text, meta, shown)
    except _script.ScriptError:
        return False
    return True


def _ready(ex: dict, slots: dict, meta: dict, shown) -> str | None:
    """The example as the model is shown it, or None when it does not hold here."""
    code, refused = _fill(ex["script"], slots), _fill(ex["refused"], slots)
    if code is None or refused is None:
        return None
    if code and not _takes(code, meta, shown):
        return None
    if refused and _takes(refused, meta, shown):
        return None                             # it can be done by now
    return "\n".join([code] * bool(code) + [f"# {x}" for x in ex["note"].splitlines()])


def examples(text: str, meta: dict, shown=None, own=None) -> list[dict]:
    """The worked examples for a request: [{"ask", "answer", "score"}], best
    first, at most MAX_EXAMPLES. `own` is the user's own file of them."""
    bank = load(_OWN, *([own] if own else []))
    weight = _weights(bank)
    ranked = sorted(((max((score(text, a, weight), a) for a in ex["asks"]), i)
                     for i, ex in enumerate(bank)), key=lambda r: (-r[0][0], r[1]))
    out: list[dict] = []
    slots = None
    for (fit, ask), i in ranked:
        if fit < THRESHOLD or len(out) == MAX_EXAMPLES \
                or out and fit < RUNNER_UP * out[0]["score"]:
            break
        slots = _slots(text, meta, shown) if slots is None else slots
        answer = _ready(bank[i], slots, meta, shown)
        if answer:
            out.append({"ask": ask, "answer": answer, "score": round(fit, 2)})
    return out


def examples_block(got: list[dict]) -> str:
    if not got:
        return ""
    head = "Worked example" + "s" * (len(got) > 1)
    return (f"{head}, checked on this file. Use the form; take the fields, levels, times "
            "and numbers from the request, not from here:\n"
            + "\n".join(f"Asked: {e['ask']}\n{e['answer']}" for e in got))


# -------------------------------------------------------------- the mistakes

_HEAD = ("# Scripts the checker refused\n\n"
         "Written by ncchat, read back with requests like these. Lines of a script are "
         "joined with ` ; `.\nEdit or delete any row.\n\n"
         "| date | request | refused | why | then accepted |\n|---|---|---|---|---|\n")


def _cell(text: str, most: int) -> str:
    lines = [x.strip() for x in text.splitlines()
             if x.strip() and not x.lstrip().startswith("#")]
    return " ; ".join(lines)[:most].strip()


def _rows(path: Path) -> list[list[str]]:
    """The rows of the table, oldest first; a line that is not one is passed over."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    out = []
    for line in text.splitlines():
        cells = [c.strip().replace("\\|", "|")
                 for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
        if len(cells) == 5 and cells[0][:2].isdigit():
            out.append(cells)
    return out[-KEPT:]


def remember(path: Path | None, record: dict) -> int:
    """Write down what was refused while a request was answered, once each,
    with the script accepted in the end: how many rows were new."""
    from . import script_of

    if path is None:
        return 0
    refused = [(str((t.get("args") or {}).get("script") or ""), t["result"][9:])
               for t in record.get("tools", []) if t.get("tool") == "check_script"
               and isinstance(t.get("args"), dict)
               and str(t.get("result", "")).startswith("refused: ")]
    refused += [(script_of(r["reply"]), r["refused"]) for r in record.get("rounds", [])
                if r.get("refused")]
    known = {(row[2], row[3]) for row in _rows(path)}
    new = []
    for script, why in refused:
        row = (_cell(script, 400), _cell(why, 300))
        if row[0] and row not in known:
            known.add(row)
            new.append([time.strftime("%Y-%m-%d"), _cell(record.get("request", ""), 200),
                        *row, _cell(record.get("script") or "", 400)])
    if not new:
        return 0
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # an editor may have left no newline at the end
        cut = path.exists() and path.read_bytes()[-1:] not in (b"", b"\n")
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8", errors="replace") as out:
            out.write((_HEAD if out.tell() == 0 else "\n" * cut)
                      + "".join("| " + " | ".join(c.replace("|", "\\|") for c in row)
                                + " |\n" for row in new))
    except OSError:
        return 0
    return len(new)


def mistakes(path: Path | None, text: str, meta: dict, shown=None) -> list[dict]:
    """The mistakes made before on requests like this one, newest first among
    equals: [{"refused", "why", "accepted"}]. Each is checked again, on this
    file: it must still be refused for the same reason."""
    if path is None:
        return []
    rows = _rows(path)
    weight: dict[str, float] = {}
    ranked = sorted(((score(text, row[1], weight), i) for i, row in enumerate(rows)),
                    key=lambda r: (-r[0], -r[1]))
    out: list[dict] = []
    for fit, i in ranked:
        if fit < THRESHOLD or len(out) == MAX_MISTAKES:
            break
        _, _, refused, why, accepted = rows[i]
        try:
            _script.read(refused.replace(" ; ", "\n"), meta, shown)
            continue                            # the viewer takes it now
        except _script.ScriptError as exc:
            if _cell(str(exc), 300) != why or any(m["why"] == why for m in out):
                continue                        # another file's fault, or said already
        accepted = accepted.replace(" ; ", "\n")
        out.append({"refused": refused.replace(" ; ", "\n"), "why": why,
                    "accepted": accepted if accepted and _takes(accepted, meta, shown)
                    else ""})
    return out


def mistakes_block(got: list[dict]) -> str:
    if not got:
        return ""
    return ("Refused before on requests like this one; do not write these again:\n"
            + "\n".join(f"{m['refused']}\n  refused: {m['why']}"
                        + (f"\n  the checker then took:\n{m['accepted']}"
                           if m["accepted"] else "") for m in got))
