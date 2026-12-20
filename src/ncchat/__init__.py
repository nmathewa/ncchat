"""A view asked for in plain words, written as a script by a model.

The ncchat add-on, `pip install ncchat`, for two viewers: gmpas, and ncvista
on its own. Each reaches it through its `_addons` and shows no chat panel
without it; `_host` says which one is running.

    "wind speed at the third level over the Maritime Continent, in Mercator"

becomes

    var    = hypot(u, v)
    level  = 2
    proj   = Mercator
    region = 90, 150, -15, 15

The model is the one named in a small file (see `config_path`): an Ollama
server by default, or any server that speaks the OpenAI chat API (vLLM,
llama.cpp, LM Studio, a hosted one), or Anthropic's API. ncchat ships no model
and talks to no server but that one, over plain HTTP: every provider is one
request built by `_request` and one answer read by `_answer`, so chat needs no
client package and nothing beyond the standard library.

The model is told what the open file holds and which keys a script may set,
and is asked for script lines and nothing else. Its reply is text, and it is
treated as text: the viewer's `script` parses it and checks it against the file, so
the worst a wrong reply can do is name a setting that is refused. One refusal
is sent back for a second try. Nothing the model writes is ever evaluated.

The configuration is `key = value` lines, as a script is:

    url   = http://127.0.0.1:11434
    model = qwen2.5-coder:7b

`provider` is `ollama` (the default), `openai` -- `url` is then the API's base,
such as http://127.0.0.1:8000/v1 -- or `anthropic`, whose `url` may be left
out. `key` (sent as the server expects it), `timeout` (seconds) and `log` are
optional; with no `key`, `$GMPAS_CHAT_KEY` is used. `think = off` asks an
Ollama model not to reason before it answers, and caps the reply's length: a
small model can otherwise reason for thousands of tokens over a two-line script.

Every request is written down once a model is configured, with each reply the
model gave, if it was asked, and what became of it, as one JSON line in
`log_path()` -- on this machine only. That file is what a smaller model can
later be taught from. `log = off` stops it, and `log = <file>` moves it.

Agent mode. With `agent = on` (the default, whatever the provider) the model
may take a few steps before it answers, by calling tools the same three ways
over: Ollama's `tools` and `tool_calls`, the OpenAI API's `tools` and `tool`
replies, Anthropic's `tool_use` and `tool_result` blocks. The tools are
`describe_file` (what the file holds), `check_script` (parse and check a script
against the file and the view, nothing drawn), and `apply` (the final script,
with a note for the user if there is one). A plain-text reply ends the run too,
as in the one-shot path. Where the running viewer can, there are also tools
that read numbers from the file: `value_at` (one place), `extreme` (the largest
or smallest in a box) and `box_stats` (the mean, spread and range of a box).
The viewer computes them; their arguments are read as script lines are, and the
numbers go to the model named in chat.conf like the rest. At most `steps`
rounds of tool calls are taken (default 6, each request bounded by `timeout`);
a model that is still calling tools after that is asked once more the one-shot
way. The script it ends with goes through the same checker and the same single
retry as ever, and nothing it says is evaluated. `agent = off` keeps the
one-shot path exactly, which is also the only path for a model that cannot call
tools. Every tool call and its result is kept in the log.

A number in an answer has to come from somewhere. One that is neither in the
request, the view or the file's description, in a run where no tool read a
number, is sent back once; a model that keeps to it is not shown. This covers
answers with no script: a comment beside a script is not checked.

An advisor. `advisor = <model>` names a second, stronger model that the first
one can lean on, so a small local model answers most requests and the larger
one is asked only when it is needed:

    advisor          = gpt-oss:120b
    advisor_url      = https://ollama.com
    advisor_key      = ...

`advisor_provider`, `advisor_url` and `advisor_key` are the first model's when
left out; a key is never sent to an address it was not given for. The model
may ask it a question (the tool `ask_advisor`, twice a run at most), and when
the checker has refused the model's script twice the advisor writes it
instead. What it is sent is what the first model was: the request, the view,
the file's description, and any number a tool has read. Its advice is text
like any other, and its script goes through the same checker. It is also asked
without the model's doing when the same refusal comes back twice in a run.

Worked examples and past mistakes. A request close to one in the cookbook is
sent with that example, and one like a request that went wrong before with what
was refused then (ncchat.cookbook says how both are chosen and checked). The
user's own examples go in `cookbook.txt` beside chat.conf; the mistakes are in
`chat-mistakes.md` beside the log. `examples = off` and `mistakes = off` stop
them, and `log = off` keeps no mistakes either.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from ._host import script as _script

#: the add-on API this package was built for (`_addons.API` in either viewer)
CORE_API = 1

#: The longest request taken, in characters.
MAX_TEXT = 500
DEFAULT_TIMEOUT = 120.0
_KEYS = ("provider", "url", "model", "key", "timeout", "log", "think", "agent", "steps",
         "think_limit",
         "context", "advisor", "advisor_provider", "advisor_url", "advisor_key",
         "examples", "mistakes")
PROVIDERS = ("ollama", "openai", "anthropic")
_ANTHROPIC_URL = "https://api.anthropic.com"
_ANTHROPIC_VERSION = "2023-06-01"
#: The longest reply asked of an Ollama model that does not think first, and the
#: room kept for one.
MAX_REPLY_TOKENS = 2048
#: The room kept for a model that may think first. Thinking fills the same
#: context, and a model that runs out of it answers with nothing at all:
#: gemma4:26b thought for 4,600 tokens over a two-line script.
THINKING_TOKENS = 8192
#: the same where chat.conf turns thinking on: a small model thinks longer
LONG_THINKING_TOKENS = 16384
#: The same for Anthropic's models, whose thinking counts toward it.
ANTHROPIC_REPLY_TOKENS = 16000
#: The context an Ollama model is given, in tokens, unless chat.conf says
#: `context = N`: at least this, more when a request needs it. Ollama's own
#: default is 4,096 in recent releases, and a prompt longer than the context
#: is cut without an error -- the MPAS demo's field list alone is ~4,700.
MIN_CONTEXT = 8192
MAX_CONTEXT = 131072
#: A prompt this full of its context is said on the terminal: it may be cut.
CONTEXT_WARN = 0.9
#: How many rounds of tool calls an agent run may take.
#: seconds a local model may think before it is asked again without thinking;
#: chat.conf's `think_limit`, where 0 means no limit
THINK_LIMIT = 30.0
DEFAULT_STEPS = 6
MAX_STEPS = 20
#: How many questions one run may put to the advisor.
MAX_ADVICE = 2
_ON = ("on", "yes", "true", "1")
_OFF = ("off", "no", "false", "0")


_CALLS = re.compile(r"[A-Za-z_(][\w.() +*/-]*\(")


class ChatError(ValueError):
    """A request that could not be turned into a script; the message says why.

    `kind` says which way it failed: "said" when the model answered in words
    that it cannot, "refused" when its script was refused twice, "unread" when
    it kept to a number that was not read from the file, "server"
    when the model could not be reached, "no_tools" when the server refused
    the tools offered, and "request" for the rest. `status` is the server's
    HTTP status, when it answered with one.
    """

    def __init__(self, message: str, kind: str = "request", status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status = status


def log_path(cfg: dict | None = None) -> Path | None:
    """Where requests and replies are written, or None when that is off."""
    named = (cfg or {}).get("log") or os.environ.get("GMPAS_CHAT_LOG") or ""
    if named.lower() in ("off", "no", "false", "0"):
        return None
    if named:
        return Path(named).expanduser()
    base = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(base).expanduser() / "gmpas" / "chat.jsonl"


def _log(cfg: dict, record: dict) -> None:
    """One request, as one line. A log that cannot be written is not a reason
    to refuse the request."""
    path = log_path(cfg)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # requests and replies are this user's to read, not the group's
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        # half an emoji in a reply is not valid UTF-8; its escape is valid JSON
        with os.fdopen(fd, "a", encoding="utf-8", errors="backslashreplace") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def config_path() -> Path:
    """Where the configuration is read from: `$GMPAS_CHAT_CONFIG`, or
    `chat.conf` in gmpas's configuration directory."""
    named = os.environ.get("GMPAS_CHAT_CONFIG")
    if named:
        return Path(named).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or "~/.config"
    return Path(base).expanduser() / "gmpas" / "chat.conf"


def _config_text(path: Path) -> str:
    """The file as text; FileNotFoundError is the caller's to read."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ChatError(f"{path}: this is not UTF-8 text") from None
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ChatError(f"{path}: {exc.strerror}") from None


def load_config(path=None) -> dict | None:
    """The configuration, or None when there is no file or it names nothing
    (empty, or only comments). Raises ChatError for a file that names
    something and cannot be used."""
    path = Path(path) if path else config_path()
    try:
        text = _config_text(path)
    except FileNotFoundError:
        return None
    out: dict = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line[0] in "#!":
            continue
        name, eq, value = line.partition("=")
        name, value = name.strip().lower(), value.strip().strip("\"'")
        if not eq or name not in _KEYS:
            raise ChatError(f"{path}, line {n}: expected one of "
                            f"{', '.join(_KEYS)} = value")
        out[name] = value
    if not out:
        return None             # empty, or only comments: no model, as with no file
    provider = out.get("provider", "ollama").lower()
    if provider not in PROVIDERS:
        raise ChatError(f"{path}: provider is one of {', '.join(PROVIDERS)}")
    if "provider" in out:
        out["provider"] = provider
    if provider == "anthropic" and not out.get("url"):
        out["url"] = _ANTHROPIC_URL
    for name in ("url", "model"):
        if not out.get(name):
            raise ChatError(f"{path}: {name} is not set")
    try:
        out["timeout"] = float(out.get("timeout") or DEFAULT_TIMEOUT)
        if not 0 < out["timeout"] < float("inf"):
            raise ValueError
    except ValueError:
        raise ChatError(f"{path}: timeout takes a number of seconds") from None
    out["url"] = out["url"].rstrip("/")
    for name in ("agent", "examples", "mistakes"):
        named = out.get(name, "on").lower()
        if named not in _ON + _OFF:
            raise ChatError(f"{path}: {name} is on or off")
        if name in out or name == "agent":
            out[name] = named in _ON
    if "context" in out:
        try:
            out["context"] = int(out["context"])
        except ValueError:
            out["context"] = 0
        if not 1024 <= out["context"] <= MAX_CONTEXT:
            raise ChatError(f"{path}: context is a number of tokens from 1024 to "
                            f"{MAX_CONTEXT}")
    if "think_limit" in out:
        try:
            out["think_limit"] = float(out["think_limit"])
            if not 0 <= out["think_limit"] < float("inf"):
                raise ValueError
        except ValueError:
            raise ChatError(f"{path}: think_limit takes a number of seconds, "
                            f"or 0") from None
    if "steps" in out:
        try:
            out["steps"] = int(out["steps"])
        except ValueError:
            out["steps"] = 0
        if not 1 <= out["steps"] <= MAX_STEPS:
            raise ChatError(f"{path}: steps is a whole number from 1 to {MAX_STEPS}")
    if not out.get("advisor"):
        if any(out.get(f"advisor_{name}") for name in ("provider", "url", "key")):
            raise ChatError(f"{path}: advisor is not set: name the model that advises")
    elif out.get("advisor_provider", "ollama").lower() not in PROVIDERS:
        raise ChatError(f"{path}: advisor_provider is one of {', '.join(PROVIDERS)}")
    elif out.get("advisor_provider", provider).lower() != provider \
            and not _advisor_url(out):
        raise ChatError(f"{path}: advisor_url is not set")
    return out


def _advisor_url(cfg: dict) -> str:
    """The advisor's address: its own, its provider's, or the first model's."""
    given = cfg.get("advisor_provider", "").lower()
    return (cfg.get("advisor_url") or (_ANTHROPIC_URL if given == "anthropic" else "")
            or ("" if given and given != cfg.get("provider", "ollama") else cfg["url"])
            ).rstrip("/")


def _advisor(cfg: dict) -> dict | None:
    """The advisor's own configuration, or None when none is named. It has the
    first model's key only at the first model's address."""
    if not cfg.get("advisor"):
        return None
    url = _advisor_url(cfg)
    provider = (cfg.get("advisor_provider") or cfg.get("provider", "ollama")).lower()
    same = url == cfg["url"] and provider == cfg.get("provider", "ollama")
    key = cfg.get("advisor_key") or (_key(cfg) if same else "")
    return {"provider": provider, "url": url, "model": cfg["advisor"], "key": key,
            "only_key": True, "timeout": cfg["timeout"],
            **({"context": cfg["context"]} if cfg.get("context") else {})}


MODES = ("local", "auto", "cloud")


def _is_local(model: dict) -> bool:
    """Whether what is sent to this model stays on this machine: an address of
    this machine, and not a model Ollama passes on to its cloud."""
    from urllib.parse import urlsplit

    host = (urlsplit(model.get("url", "")).hostname or "").lower()
    name = model.get("model", "").lower()
    return (host == "localhost" or host == "::1" or host.startswith("127.")) \
        and not name.endswith((":cloud", "-cloud"))


def modes(cfg: dict) -> list[str]:
    """The settings the page may offer with these models."""
    named = [cfg] + [m for m in (_advisor(cfg),) if m]
    local = [_is_local(m) for m in named]
    return ["auto"] + (["local"] if any(local) else []) \
        + (["cloud"] if not all(local) else [])


def _in_mode(cfg: dict, mode: str) -> dict:
    """`cfg` as the toggle asks: "local" uses only a model on this machine,
    and no advisor elsewhere; "cloud" uses the one elsewhere; "auto", or
    nothing, is the file as written."""
    if mode not in ("local", "cloud"):
        return cfg
    advisor = _advisor(cfg)
    want = mode == "local"
    rest = {k: v for k, v in cfg.items()
            if not k.startswith("advisor") and k not in ("think", "think_limit")}
    if _is_local(cfg) == want:
        out = {k: v for k, v in cfg.items() if not k.startswith("advisor")}
    elif advisor and _is_local(advisor) == want:
        out = {**rest, **advisor}
    else:
        raise ChatError(f"no {mode} model is named in chat.conf", kind="said")
    return out


def _taught(cfg: dict, text: str, meta: dict, shown, record: dict) -> str:
    """The worked example and the past mistakes for a request, as the text
    added to it (ncchat.cookbook); empty when none is close to it. Which ones
    is kept in the record."""
    from . import cookbook

    examples, mistakes = [], []
    if cfg.get("examples", True):
        examples = cookbook.examples(text, meta, shown,
                                     config_path().with_name("cookbook.txt"))
        record["examples"] = [e["ask"] for e in examples]
    if cfg.get("mistakes", True):
        mistakes = cookbook.mistakes(_mistakes_path(cfg), text, meta, shown)
        record["mistakes"] = [m["why"] for m in mistakes]
    return "\n\n".join(filter(None, (cookbook.examples_block(examples),
                                     cookbook.mistakes_block(mistakes))))


def _mistakes_path(cfg: dict) -> Path | None:
    """Where refused scripts are kept: beside the log, and off with it."""
    log = log_path(cfg)
    return log.with_name("chat-mistakes.md") if log and cfg.get("mistakes", True) else None


def settings() -> dict:
    """What the page's model form shows: the configuration without its key.

    `configured` is whether a request can be sent; `error` is a file that is
    there and cannot be used, said as load_config says it."""
    path = config_path()
    out = {"configured": False, "path": str(path), "providers": list(PROVIDERS),
           "provider": "ollama", "url": "", "model": "", "has_key": False}
    try:
        cfg = load_config(path)
    except ChatError as exc:
        return {**out, "error": str(exc)}
    if cfg is None:
        return out
    log = log_path(cfg)
    return {**out, "configured": True, "provider": cfg.get("provider", "ollama"),
            "url": _shown_url(cfg["url"]), "model": cfg["model"],
            "has_key": bool(cfg.get("key")), "agent": cfg["agent"],
            "advisor": cfg.get("advisor", ""), "modes": modes(cfg),
            "log": str(log) if log else ""}


#: what the page may set; the rest of the file is kept as it is
_FORM = ("provider", "url", "model", "key")


def save_settings(given: dict) -> dict:
    """Write the page's model form into the configuration file, and return
    `settings()` for it. Raises ChatError, writing nothing, when it is wrong.

    Only provider, url, model and key are written; every other line of the
    file (timeout, log, agent, comments) stays. An empty key keeps the one
    the file has, and `clear_key` removes it; a new address drops it, and the
    advisor's with it when the advisor has no address of its own. The file is
    this user's alone: it may hold a key."""
    clean: dict = {}
    for name in ("provider", "url", "model", "key"):
        value = given.get(name)
        if value is None:
            continue
        if not isinstance(value, str) or len(value) > 500 or \
                any(not c.isprintable() or c in "\"'" for c in value):
            raise ChatError(f"{name}: one line of plain text, please")
        clean[name] = value.strip()
    provider = clean.get("provider") or "ollama"
    if provider not in PROVIDERS:
        raise ChatError(f"provider is one of {', '.join(PROVIDERS)}")
    url = clean.get("url", "")
    if not url and provider == "anthropic":
        url = _ANTHROPIC_URL
    if not re.match(r"^https?://[^\s/]", url):
        raise ChatError("url: the server's address, starting http:// or https://")
    if not clean.get("model"):
        raise ChatError("model: the name of a model that server has")

    path = config_path()
    try:
        lines = _config_text(path).splitlines()
    except FileNotFoundError:
        lines = []
    old: dict = {}
    kept = []
    for raw in lines:
        name = raw.partition("=")[0].strip().lower()
        if "=" in raw and name in _FORM:
            old[name] = raw.partition("=")[2].strip().strip("\"'")
            continue
        kept.append(raw)
    # a saved key goes only to the server it was saved for: a new address
    # needs its key given again, so the form cannot send it somewhere else
    same = (old.get("url", "").rstrip("/") == url.rstrip("/")
            and (old.get("provider") or "ollama").lower() == provider)
    key = "" if given.get("clear_key") else \
        (clean.get("key") or (old.get("key", "") if same else ""))
    # so does the advisor's, when its address is the first model's
    named = {raw.partition("=")[0].strip().lower() for raw in kept
             if raw.partition("=")[2].strip().strip("\"'")}
    if not same and "advisor_url" not in named:
        kept = [raw for raw in kept
                if raw.partition("=")[0].strip().lower() != "advisor_key"]
    written = [f"provider = {provider}", f"url      = {url}",
               f"model    = {clean['model']}"] + ([f"key      = {key}"] if key else [])
    text = "\n".join(written + kept).rstrip() + "\n"

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(text)
    try:
        load_config(tmp)                  # a file that would not load is not kept
    except ChatError as exc:
        tmp.unlink(missing_ok=True)
        raise ChatError(str(exc).replace(str(tmp), str(path))) from None
    os.replace(tmp, path)
    os.chmod(path, 0o600)
    return settings()


_LANGUAGE = """\
A script is a few lines that read like Python with xarray. It is not run as
Python: only the forms below exist. Counting is from 0; time=-1 is the last step.

Pick from a field as xarray does, by the file's own axis names (each field
below says what its level axis is called and lists its values with units):
{PICKS}Make a field (then draw it with shade):
  spd = hypot(u, v)                also a - b, a * 1000, a / b, diff(a)
{METPY}{TIME}Ask where a field is largest or smallest in view. The page answers with the
value and the place and leaves the picture alone, so write this line only:
  snow.max()                       also .min(); .isel() picks a step or level
  mark(snow.max())                 the same, and the place is marked on the map
  mark(lon=147.4, lat=-2.0)        marks a place and shows the value there
  x.sel(lat=-2.0, lon=147.4)       the value of x at a place (the nearest point);
                                   series(x.sel(lat=-2.0, lon=147.4)) and
                                   profile(...) are read there too
Frame the map:
  view(region="Bay of Bengal")     a place by its name: a country, a US state, a
                                   sea, a desert, a climate region such as
                                   "Nino 3.4" (the places a request names are
                                   listed with it)
  view(region=(west, east, south, north))
  view()                           the whole area again
  view(proj="Mercator")            a projection; shade() only
  view(proj="Orthographic", lon0=120, lat0=10)
  view(proj="lonlat")              back to the plain map
Draw one field -- the call chooses the kind of plot:
  shade(x, cmap="viridis", vmin=0, vmax=30, levels="(0,30,2)")   the fast map
    more options: levels="20" (that many colours), reverse=True,
    norm="log" (also "symlog", "power"), center=0, extend="both"
  contourf(x)   contour(x)   pcolormesh(x)   imshow(x)   hist(x)   hovmoller(x)
  series(x, lon=147.4, lat=-2.0)   profile(x, lon=147.4, lat=-2.0)
{HOV}Draw several things as one figure, in order, the first underneath:
  contourf(t.isel(time=0, level=3), cmap="RdBu_r", levels=[270, 280, 290])
  contour(z.isel(time=0, level=3), colors="black", levels=10)
  vectors(u.isel(time=0, level=3), v.isel(time=0, level=3), stride=4)
  also barbs(u, v) and streamlines(u, v); every layer picks the same time.
  contour options: levels=10 (a count) or [0, 5, 10] (values; [28] is the
    one line at 28), colors="black", linewidths=1,
    labels=True, label_fontsize=8, label_every=2, cmap="viridis"
  contourf options: levels, cmap, vmin, vmax
  vectors options: stride=4 (every 4th point), color="black", scale, colorize=True
  gridvalues(t) writes the numbers on the map.
  The map itself, each a call with options and no field:
    coastlines(color="black", linewidth=0.8, resolution="10m")
    borders()  states()  rivers(color="blue")  lakes()  land(facecolor="lightgray")
    (borders() is between countries, states() between states and provinces)
    ocean(facecolor="lightblue")  gridlines(labels=True, dlon=10, dlat=10)
    Draw land() and ocean() before the fields they sit under.
  text("10:00 local time", x=0.5, y=0.9, fontsize=14, background="white")
    writes words on the map (x, y: 0 to 1 across and up the map). The words
    may hold {local_time} (UTC plus lon/15 hours at the middle of the view),
    {time} {date} {utc} {lon} {lat} {lon_min} {lon_max} {lat_min} {lat_max};
    they are filled in from the step and the view. figure(title=, subtitle=)
    takes the same names.
  figure(title="...", subtitle="...", projection="Robinson", look="ferret",
         colorbar="right")   projection: PlateCarree, Robinson, Mollweide,
         EqualEarth, Orthographic, NorthPolarStereo, SouthPolarStereo,
         LambertConformal, Mercator; look: matplotlib, grads, ferret
{EXPRESSIONS}  Such a figure takes its
  projection from figure(projection=), not from view(proj=).
"""


#: said only where the viewer's script takes them and a field offers the plot
_HOV = """\
  hovmoller(x, band=(-15, 15), lons=(120, 180), steps=(0, 100))
    band= the latitudes averaged over, south then north; lons= west then east;
    steps= the first and last step read (0 first, -1 last). Each is optional.
"""

#: said only with more than one file open
_OTHER_FILES = """\
Another open file's field is b.t2m, b being the file's id, or t2m[d=2], 2 its
number. It is drawn only as a layer of a figure with at least one other line:
  contourf(b.t2m)
  coastlines()
It is not used inside an expression, and one layer reads one file. hovmoller,
hist, series, profile and the other plots of their own draw only the file on
the page: there is no Hovmoller of a second file, so say that in one `# ` line.
"""


def _takes_hov(meta: dict) -> bool:
    return bool(getattr(_script, "_HOV_KEYS", None)) and any(
        "hovmoller" in (v.get("kinds") or []) for v in meta.get("variables", []))


def _open_files(meta: dict) -> list[str]:
    """One line for each open file, when there are several."""
    rows = meta.get("dataset_rows") or []
    if len(rows) < 2:
        return []
    info = meta.get("dataset_info") or {}
    out = ["Open files, by number and id:"]
    for row in rows:
        fields = (info.get(row["id"]) or {}).get("spatial") or []
        here = " (the file on the page)" if row["id"] == meta.get("ident") else ""
        out.append(f"  {row['num']} {row['id']}: {row['file']}{here}; fields "
                   + ", ".join(map(str, fields)))
    return out


_OVER_TIME = """\
A field reduced over time is a field too (draw it, combine it, ask about it):
  sst.sel(month=12).mean("time")           every December, averaged
  sst.sel(season="DJF").mean("time")       a season: DJF, MAM, JJA, SON
  sst.sel(hour=6).mean("time")             one hour of the day, as the time
                                           labels give it (UTC in MPAS output);
                                           a diurnal composite. For a local hour,
                                           pick the labels' hour nearest to it
                                           and say which in a # comment
  sst.sel(year=2012).max("time")           also .min("time"); month and year
                                           take a list: month=[6, 7, 8]
  sst.sel(time="2012").mean("time")        a date, as far as it is given
  sst.sel(time=slice("2012-12", "2013-02")).mean("time")   both ends included
  sst.isel(time=slice(0, 12)).mean("time")                 by number
  sst.mean("time")                         every step
  An anomaly is a field minus its mean: sst - sst.sel(month=12).mean("time").
  One step by its date needs no reduction: sst.sel(time="2012-12").
  A derived field is computed at each step, then reduced:
  hypot(u, v).mean("time") is the mean wind speed, which differs from
  hypot(u.mean("time"), v.mean("time")), the speed of the mean wind.
"""


def _picks(meta: dict) -> str:
    """The pick lines of the language, written with this file's own names."""
    time = meta.get("time_dim") or "time"
    leveled = next((v for v in meta.get("variables", []) if v.get("levels", 1) > 1),
                   None)
    labels = meta.get("labels") or ["2012-03-01 12:00"]
    if leveled is None:
        return (f"  x.isel({time}=0)          a step, by number\n"
                f'  x.sel({time}="{labels[0]}")   a step, by its label\n'
                "  (No field here has levels.)\n")
    dim = leveled.get("dim") or "level"
    name, values = leveled["name"], leveled.get("level_values")
    out = (f"  {name}.isel({time}=0, {dim}=3)     a step and a level, by number from 0\n"
           f'  {name}.sel({time}="{labels[0]}")   a step, by its label\n')
    if values:
        units = leveled.get("level_units") or "the axis's own units"
        out += (f"  {name}.sel({dim}={values[len(values) // 2]:g})   a level, by its value "
                f"in {units}, as listed;\n"
                f"      a value between two listed levels picks the nearest\n")
    else:
        out += f"  ({name}'s levels have no values: pick them by number.)\n"
    return out


def _field_line(v: dict) -> str:
    """One field of the file, as the model is told it: what system_prompt
    and describe_file both list, so the two cannot drift apart."""
    out = f"  {v['name']}: {v.get('label') or v['name']}"
    if v.get("levels", 1) > 1:
        dim = v.get("dim") or "level"
        out += f"; {v['levels']} levels on {dim}, numbered 0 to {v['levels'] - 1}"
        if v.get("level_values"):
            out += " = " + ", ".join(f"{x:g}" for x in v["level_values"]) \
                + f" {v.get('level_units') or '(no units)'}".rstrip()
    for key in ("standard_name", "cell_methods"):
        if v.get(key):
            out += f"; {key}: {_one_line(v[key])}"
    if v.get("kinds"):
        out += f"; plots: {', '.join(v['kinds'])}"
    return out


def _one_line(value) -> str:
    """A file's own attribute, fit for the prompt: one line, and not long."""
    return " ".join(str(value).split())[:120]


def _about(meta: dict) -> str:
    """What the file says it is, from meta["attrs"] where the viewer gives it."""
    attrs = meta.get("attrs") or {}
    said = "; ".join(f"{key}: {_one_line(attrs[key])}"
                     for key in ("title", "source", "institution") if attrs.get(key))
    return f"About this file -- {said}" if said else ""


_METPY = """\
  mpcalc.wind_speed(u, v)          a MetPy calculation, with units: also
      wind_direction(u, v), dewpoint_from_relative_humidity(t, rh),
      relative_humidity_from_dewpoint(t, td), potential_temperature(p, t),
      equivalent_potential_temperature(p, t, td), moist_static_energy(z, t, q),
      specific_humidity_from_dewpoint(p, td), saturation_vapor_pressure(t),
      geopotential_to_height(z), heat_index(t, rh). A pressure may be the
      level axis itself: mpcalc.potential_temperature(plev, t).
  Geopotential height in metres is geopotential / 9.80665: z / 9.80665
  (geopotential_to_height gives another height, the geometric one).
"""


def _have_metpy() -> bool:
    """Whether MetPy is installed (gmpas[calc]): the model is told about
    MetPy calculations only where they can run."""
    import importlib.util

    return importlib.util.find_spec("metpy") is not None


#: the hour of a dated step label, "2012-02-01 06:00"
_HOUR = re.compile(r"^\d{1,5}-\d{1,2}-\d{1,2}[ T](\d{1,2})")


def system_prompt(meta: dict) -> str:
    """What the model is told: the task, the language, and the open file."""
    line = _field_line

    variables = "\n".join(line(v) for v in meta.get("variables", []))
    labels = meta.get("labels") or []
    steps = meta.get("steps", len(labels))
    times = f"{steps} time step(s) on {meta.get('time_dim') or 'time'}, " \
            f"0 to {max(steps - 1, 0)}"
    if labels:
        times += f"; the first is {labels[0]}, the last {labels[-1]}"
        hours = sorted({int(h[1]) for h in map(_HOUR.match, labels) if h})
        if hours and len(hours) < 24:
            times += f"; the hours of the day here are {', '.join(map(str, hours))}"
    home = meta.get("home")
    where = (f"The data covers longitude {home[0]:g} to {home[1]:g} and latitude "
             f"{home[2]:g} to {home[3]:g}; give regions in that longitude range.\n"
             if home else "")
    expressions = ("  A layer may be arithmetic on a field: "
                   "contour(skintemp - 273.15).\n") if meta.get("layer_expressions") \
        else "  A layer draws a field of the file, not an expression.\n"
    projections = [p for p in meta.get("projections") or [] if p != "auto"]
    over_time = _OVER_TIME if meta.get("time_statistics") else \
        "  (No average over time on this file: say so if one is asked for.)\n"
    language = _LANGUAGE.replace("{EXPRESSIONS}", expressions) \
                        .replace("{TIME}", over_time).replace("{PICKS}", _picks(meta)) \
                        .replace("{METPY}", _METPY if _have_metpy() else "") \
                        .replace("{HOV}", _HOV if _takes_hov(meta) else "")
    about = _about(meta) + "\n" if _about(meta) else ""
    files = _open_files(meta)
    others = _OTHER_FILES + "\n".join(files) + "\n\n" if files else ""
    layers = "" if meta.get("layer_schema") else \
        "This file is drawn one field at a time: no layers, no winds.\n"
    return (
        "You turn a request about a map of weather or climate data into a gmpas "
        "script. Reply with the script only: no explanation, no code fence.\n"
        "- Write only the lines that change. Do not repeat the view: what a "
        "script does not name stays as it is.\n"
        "- One field is `shade(x)`, or a `var = x` line: that is the fast map the "
        "user pans and zooms. Use figure(), contours, winds and the map's own "
        "layers only when the request asks for an overlay, a map feature, a "
        "title or a look; they make a still figure.\n"
        "- Contour lines, winds and the map's own layers written alone are drawn "
        "over the field on screen. To put another field underneath, begin with "
        "`var = x` or shade(x); for nothing underneath, begin with `var =`. When "
        "the view already lists draw calls, write all of them again with the "
        "change.\n"
        "- A level by its value is `x.sel(<its level axis>=value)`, with the "
        "value in that axis's own units as listed below: on an axis in Pa, 850 "
        "hPa is 85000. Pick levels and steps with .sel() and .isel(), not with "
        "`level =` or `time =` lines.\n"
        "- To clear a `key = value` setting such as vmin or levels, write it with "
        "nothing after the equals sign: `vmin =`. A layer is not a setting: to "
        "take one out of a figure, write the figure's other calls again without "
        "it.\n"
        f"- Not possible yet: {_NO_AVERAGE} a trend; a sum or "
        "a standard deviation over time; saving or animating (the page's export "
        "buttons do those); a cross-section. Say so in one line starting `# `, "
        "and do not draw something else in its place.\n"
        "- A follow-up -- there, that, the same, again, instead, undo, go back -- "
        "means the earlier requests and their replies. A `# ` line the page added "
        "to a reply is its answer: the place it names is what `there` means. "
        "`undo` and `go back` write again what the earlier reply showed. What is "
        "on screen now (the view given with the request) wins over the replies "
        "where they differ: the user may have changed it by hand.\n"
        "- A request that leaves a choice open -- any projection, another "
        "palette -- is met by picking one, not by asking which.\n"
        "- Asked why something was not done, or what you can do, answer in one "
        "line starting `# `. Small talk gets one friendly `# ` line that says "
        "what can be asked about the map.\n"
        "- A field is what its label says and nothing else: never draw one field "
        "in place of another.\n"
        "- Reply with script lines for every part of the request the file can "
        "show, and one line starting `# ` for each part it cannot show -- a "
        "field the file does not hold, something not possible yet, a question "
        "not about the map. A reply with no script line is that one `# ` line.\n\n"
        f"{language}\n"
        f"{others}"
        "The view now is given as a script: `key = value` lines for one field, "
        "draw calls for a figure of layers. To change a figure of layers, write "
        "all of its calls again with the change.\n\n"
        f"{about}Variables in this file:\n{variables}\n\n"
        f"{times}.\n{where}{layers}"
        # "auto" is left out: the model cannot know what it would pick, and on
        # a global file it is the plain map already on screen
        f"Projections: {', '.join(projections) or 'none'}.\n"
        f"Palettes: {', '.join(meta.get('cmaps') or [])}.\n")


def _key(cfg: dict) -> str:
    if cfg.get("only_key"):        # the advisor's: $GMPAS_CHAT_KEY is the first model's
        return cfg.get("key") or ""
    return cfg.get("key") or os.environ.get("GMPAS_CHAT_KEY") or ""


def _post(cfg: dict, messages: list[dict]) -> str:
    """One round with the model, no tools: the reply's text."""
    return _send(cfg, messages)["text"]


def _talk(cfg: dict, messages: list[dict], tools: list[dict]) -> dict:
    """One round with the model, `tools` on offer: {"text": ..., "calls":
    [{"id", "name", "args"}]}. Arguments that were not JSON come back as the
    text, for `_run_tool` to refuse."""
    return _send(cfg, messages, tools)


def _send(cfg: dict, messages: list[dict], tools: list[dict] | None = None) -> dict:
    """One round with the model over plain HTTP, whichever provider the
    configuration names: {"text", "calls"}. Every provider is a request built
    by `_request` and an answer read by `_answer`; nothing else differs.

    A server that refuses the tools themselves -- a model without tool use --
    is a ChatError of kind "no_tools", so the caller can ask again without."""
    provider = cfg.get("provider", "ollama")
    url, headers, body = _request(cfg, provider, messages, tools)
    limit = _think_limit(cfg, provider)
    try:
        got = _post_json({**cfg, "timeout": limit} if limit else cfg, url, headers, body)
    except ChatError as exc:
        if limit and getattr(exc, "timed_out", False):
            # too long at it: the same again without thinking, and no more
            # thinking for the rest of this request
            cfg["think"], cfg["think_cut"] = "off", True
            return _send(cfg, messages, tools)
        if tools and exc.status == 400 and "tool" in str(exc).lower():
            raise ChatError(str(exc), "no_tools") from None
        raise
    _check_context(got, body)
    try:
        return _answer(provider, got)
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ChatError("the model server's answer had no message in it",
                        "server") from None


def _think_limit(cfg: dict, provider: str) -> float | None:
    """How long this round may think before it is asked again without, or None
    where it is not thinking, or the whole timeout is no longer than that."""
    think = cfg.get("think", "").lower()
    if provider != "ollama" or not think or think in _OFF:
        return None
    limit = float(cfg.get("think_limit", THINK_LIMIT))
    return limit if 0 < limit < cfg["timeout"] else None


def _context_for(cfg: dict, messages: list[dict], tools: list[dict] | None) -> int:
    """The context to ask Ollama for: chat.conf's `context`, or enough for
    this request -- its characters over three, a rough count of tokens that
    errs high, plus room for the reply -- rounded up to a power of two."""
    if cfg.get("context"):
        return int(cfg["context"])
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    if tools:
        chars += len(json.dumps(tools))
    think = cfg.get("think", "").lower()
    need = chars // 3 + (MAX_REPLY_TOKENS if think in _OFF else
                         LONG_THINKING_TOKENS if think else THINKING_TOKENS)
    size = MIN_CONTEXT
    while size < need and size < MAX_CONTEXT:
        size *= 2
    return size


def _check_context(got: dict, body: dict) -> None:
    """Say on the terminal when Ollama's prompt filled nearly all of the
    context it was given: what did not fit was dropped, without an error. So
    is an answer that ran out of it, which comes back cut short or empty."""
    import sys

    if isinstance(got, dict) and got.get("done_reason") == "length":
        print(f"ncchat: {body.get('model')} ran out of room before it finished its "
              f"answer; set a larger `context = ` in {config_path()}", file=sys.stderr)

    used = got.get("prompt_eval_count") if isinstance(got, dict) else None
    size = ((body.get("options") or {}).get("num_ctx")) if isinstance(body, dict) else None
    if isinstance(used, int) and size and used >= CONTEXT_WARN * size:
        print(f"ncchat: the chat prompt used {used:,} of the model's {size:,}-token "
              f"context, so part of it may have been cut; set a larger "
              f"`context = ` in {config_path()}", file=sys.stderr)


def _request(cfg: dict, provider: str, messages: list[dict],
             tools: list[dict] | None) -> tuple[str, dict, dict]:
    """The address, headers and body of one round, in `provider`'s shape."""
    key = _key(cfg)
    wire = _as_wire(provider, messages)
    if provider == "anthropic":
        body = {"model": cfg["model"],
                "system": "\n\n".join(m["content"] for m in messages
                                       if m["role"] == "system"),
                "messages": [m for m in wire if m["role"] != "system"],
                # no temperature: current Claude models refuse a request with one
                "max_tokens": ANTHROPIC_REPLY_TOKENS}
        headers = {"x-api-key": key, "anthropic-version": _ANTHROPIC_VERSION}
        url = cfg["url"] + "/v1/messages"
    elif provider == "openai":
        body = {"model": cfg["model"], "messages": wire, "temperature": 0,
                "stream": False}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = cfg["url"] + "/chat/completions"
    else:
        options = {"temperature": 0, "num_ctx": _context_for(cfg, messages, tools)}
        extra = {}
        think = cfg.get("think", "").lower()
        if think in _OFF:
            extra["think"] = False
            options["num_predict"] = MAX_REPLY_TOKENS
        elif think:
            extra["think"] = True if think in _ON else think
        body = {"model": cfg["model"], "messages": wire, "stream": False,
                "options": options, **extra}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = cfg["url"] + "/api/chat"
    if tools:
        body["tools"] = _tool_list(provider, tools)
    return url, headers, body


def _answer(provider: str, got: dict) -> dict:
    """{"text", "calls"} from one provider's answer. A missing part raises
    KeyError, IndexError or TypeError, which `_send` reports. A tool's name is
    text whatever was sent, for `_run_tool` to refuse."""
    if provider == "anthropic":
        blocks = got["content"]
        return {"text": "".join(b.get("text", "") for b in blocks
                                if b.get("type") == "text"),
                "calls": [{"id": b["id"], "name": str(b["name"]),
                           "args": b.get("input", {})}
                          for b in blocks if b.get("type") == "tool_use"]}
    message = got["choices"][0]["message"] if provider == "openai" else got["message"]
    calls = [{"id": c.get("id") or f"call_{i}", "name": str(c["function"]["name"]),
              "args": c["function"].get("arguments") or {}}
             for i, c in enumerate(message.get("tool_calls") or [])]
    text = message.get("content") or ""
    if not isinstance(text, str):
        raise TypeError("the reply is not text")
    return {"text": text, "calls": calls}


#: Answers worth asking again, after a pause: busy, or failing for a moment.
_AGAIN = (429, 500, 502, 503, 504, 529)
#: How many times, and the pauses between, in seconds.
_PAUSES = (1.0, 3.0)


def _post_json(cfg: dict, url: str, headers: dict, body: dict) -> dict:
    """POST `body` as JSON and read the JSON answer; any failure is a ChatError.
    A busy or briefly failing server is asked again, twice at most. The key
    goes to `url` alone: not on to where a redirect points, nor into a message."""
    import urllib.error
    import urllib.request

    key = _key(cfg)

    def shown(said: str) -> str:
        return _shown_url(said.replace(key, "<key>") if key else said)

    data = json.dumps(body).encode()
    for pause in (*_PAUSES, None):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        for name, value in headers.items():
            req.add_unredirected_header(name, value)
        try:
            with urllib.request.urlopen(req, timeout=cfg["timeout"]) as got:
                if got.geturl() != url:
                    raise ChatError(f"the model server sends requests on to "
                                    f"{shown(got.geturl())}; if that is right, give "
                                    f"that server's address as url", "server")
                return json.loads(got.read())
        except ChatError:
            raise
        except urllib.error.HTTPError as exc:
            if exc.code in _AGAIN and pause is not None:
                wait = exc.headers.get("Retry-After", "") if exc.headers else ""
                time.sleep(min(float(wait), 10.0) if wait.isdigit() else pause)
                continue
            said = exc.read().decode("utf-8", "replace")
            try:
                err = json.loads(said).get("error", said)
                said = err.get("message", said) if isinstance(err, dict) else str(err)
            except (ValueError, AttributeError):
                pass
            raise ChatError(f"the model server answered {exc.code}: {shown(said)[:300]}",
                            "server", status=exc.code) from None
        except ValueError:
            raise ChatError("the model server's answer was not JSON", "server") from None
        except Exception as exc:                 # no route, refused, timed out
            failed = ChatError(f"no answer from the model server at "
                               f"{shown(cfg['url'])}: {shown(str(exc))}", "server")
            failed.timed_out = isinstance(getattr(exc, "reason", exc), TimeoutError)
            raise failed from None
    raise AssertionError("unreachable")


def _shown_url(text: str) -> str:
    """`text` with any user:password@ taken out of the addresses in it."""
    return re.sub(r"(\w+://)[^/@\s]*@", r"\1", text)


# ------------------------------------------------------------------- agent

#: What the model may call, in JSON Schema; every provider is given the same.
TOOLS = [
    {"name": "describe_file",
     "description": "What the open file holds: its fields with their levels and "
                    "level values, its time steps and their labels, the area it "
                    "covers, the projections and palettes on offer.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "check_script",
     "description": "Check a script against the file and the view on screen "
                    "without drawing anything. Returns what the script would "
                    "set, or why it is refused.",
     "parameters": {"type": "object", "required": ["script"], "properties": {
         "script": {"type": "string", "description": "the script lines"}}}},
    {"name": "apply",
     "description": "Give the final script, which ends the run. It is checked "
                    "once more and then applied to the page.",
     "parameters": {"type": "object", "required": ["script"], "properties": {
         "script": {"type": "string", "description": "the script lines"},
         "message": {"type": "string",
                     "description": "a line for the user, if there is one to say"}}}},
]

_WHERE = {
    "var": {"type": "string", "description": "a field, or an expression such as "
                                             "hypot(u, v) or t - 273.15"},
    "time": {"type": "string", "description": "a step number from 0, or its label; "
                                              "left out, the step on screen"},
    "level": {"type": "string", "description": "a level by its value as listed, such "
              "as 850, or its number from 0; left out, the level on screen"}}
_REGION = {"type": "string", "description": "a place by name, or west, east, south, "
                                            "north; left out, the area on screen"}

#: Tools that read numbers from the file, by the viewer's method that answers
#: each: one is offered only where the running viewer has that method.
NUMBER_TOOLS = {
    "probe": {
        "name": "value_at",
        "description": "The value of a field at one place, from the nearest grid point.",
        "parameters": {"type": "object", "required": ["var", "lon", "lat"], "properties": {
            **_WHERE, "lon": {"type": "number"}, "lat": {"type": "number"}}}},
    "extreme": {
        "name": "extreme",
        "description": "The largest or smallest value of a field in an area, and where.",
        "parameters": {"type": "object", "required": ["var", "what"], "properties": {
            **_WHERE, "region": _REGION,
            "what": {"type": "string", "enum": ["max", "min"]}}}},
    "stats": {
        "name": "box_stats",
        "description": "The mean, standard deviation, smallest and largest value of a "
                       "field over an area, at one step and level.",
        "parameters": {"type": "object", "required": ["var"], "properties": {
            **_WHERE, "region": _REGION}}},
}


#: said with every number: a small model otherwise goes on to write a script
#: for what it has just been told
_SAY_IT = ("\nIf the request only asks for this number, finish now: reply with one "
           "line starting `# ` that says it, and no script. If it also asks to change "
           "the map (zoom, draw, mark, set a colour range or a level), that is not done "
           "yet: write the script that uses the number.")


def _number_tools(viewer) -> list[dict]:
    return [tool for method, tool in NUMBER_TOOLS.items()
            if callable(getattr(viewer, method, None))]


_NUMBERS_PROMPT = (
    "Tools that read numbers from the file: {names}. A question whose answer is a "
    "number is answered by calling one, then finishing with one line starting `# ` "
    "that gives the number, its units, and the area, step and level the tool says it "
    "is for; no script is needed unless the request also changes the map. Never give "
    "a number no tool gave you. To show where a field is largest or smallest on the "
    "page, x.max() and x.min() are still the script to write.\n")
#: what the system prompt says cannot be done, and what is left of it where
#: box_stats is on offer
_NO_AVERAGE = "an average or a sum over space;"
_NO_AVERAGE_MAP = ("a sum over space, or a map of an average over space (the average "
                   "over an area is a number: box_stats);")

_AGENT_PROMPT = (
    "\n\nYou may call tools before you answer. describe_file lists what the file "
    "holds; check_script says whether a script is accepted and what it would "
    "set, without drawing it. Check a script you are not sure of, and correct it "
    "if it is refused. Finish by calling apply with the final script (and a "
    "message if something could not be done), or by replying with the script "
    "lines as text. Nothing is drawn until you finish.\n")


def _args(value) -> dict:
    """A tool call's arguments as a dict; some servers send them as JSON text."""
    if isinstance(value, str):
        try:
            value = json.loads(value or "{}")
        except (ValueError, RecursionError):
            raise ValueError("the arguments were not JSON") from None
    if not isinstance(value, dict):
        raise ValueError("the arguments were not an object")
    return value


def _describe_file(meta: dict) -> str:
    """The file `meta` describes, in words: what describe_file answers."""
    out = [*filter(None, [_about(meta)]), "Fields:",
           *(_field_line(v) for v in meta.get("variables", []))]
    labels = meta.get("labels") or []
    steps = meta.get("steps", len(labels))
    times = f"{steps} time step(s) on {meta.get('time_dim') or 'time'}, " \
            f"numbered 0 to {max(steps - 1, 0)}"
    if labels and len(labels) <= 40:
        times += ": " + ", ".join(labels)
    elif labels:
        times += f"; the first are {', '.join(labels[:3])} and the last " \
                 f"{', '.join(labels[-3:])}"
    out.append(times)
    home = meta.get("home")
    if home:
        out.append(f"Area: longitude {home[0]:g} to {home[1]:g}, "
                   f"latitude {home[2]:g} to {home[3]:g}")
    projections = [p for p in meta.get("projections") or [] if p != "auto"]
    out.append(f"Projections: {', '.join(projections) or 'none'}")
    out.append(f"Palettes: {', '.join(meta.get('cmaps') or [])}")
    return "\n".join(out + _open_files(meta))


def _summary(state: dict, meta: dict) -> str:
    """What a checked script would set, one thing to a line."""
    fields = {v["name"]: v for v in meta.get("variables", [])}
    labels = meta.get("labels") or []
    out = []
    for key in ("var", "time", "level", "kind", "proj", "region", "cmap", "vmin", "vmax"):
        value = state.get(key)
        if value is None:
            continue
        note = ""
        if key == "time" and 0 <= value < len(labels):
            note = f" ({labels[value]})"
        owner = fields.get(state.get("var")) or {}
        values = owner.get("level_values") or []
        if key == "level" and 0 <= value < len(values):
            units = owner.get("level_units") or ""
            note = f" ({values[value]:g} {units})".replace(" )", ")")
        out.append(f"{key} = {value or 'lonlat' if key == 'proj' else value}{note}")
    ask = state.get("ask")
    if ask:
        big = "largest" if ask["what"] == "max" else "smallest"
        out.append(f"question: where {ask['var']} is {big} "
                   f"(the page answers it; nothing is drawn)")
    layers = (state.get("layers") or {}).get("layers")
    if layers:
        out.append("layers: " + ", ".join(str(x.get("kind")) for x in layers))
    out += [f"note: {note}" for note in state.get("notes", [])]
    return "\n".join(out) or "nothing is changed"


_LEVEL_LINE = re.compile(r"^([ \t]*level[ \t]*=[ \t]*)(\d+)[ \t]*$", re.M)


def _by_value(written: str, meta: dict, shown) -> str:
    """`level = 500` on fields that have no level number 500, but do have a
    level of 500 hPa (or 500 Pa): the line with its unit, which the viewer
    reads as the value. A number that is a level number is left as one."""
    hit = _LEVEL_LINE.search(written)
    if not hit:
        return written
    n = int(hit[2])
    fields = {v["name"]: v for v in meta.get("variables", [])}
    words = re.findall(r"[A-Za-z_]\w*", "\n".join(
        line for line in written.splitlines() if not line.lstrip().startswith("#")))
    used = [fields[w] for w in words if w in fields and fields[w].get("levels", 1) > 1] \
        or [fields[w] for w in (shown,) if w in fields]
    units = set()
    for field in used:
        unit = (field.get("level_units") or "").strip().lower()
        values = field.get("level_values") or []
        if n < field.get("levels", 1) or unit not in ("hpa", "mb", "mbar", "pa"):
            return written
        if n in values:
            units.add("Pa" if unit == "pa" else "hPa")
        elif unit == "pa" and n * 100 in values:
            units.add("hPa")
        else:
            return written
    if len(units) != 1:
        return written
    return _LEVEL_LINE.sub(rf"\g<1>{n} {units.pop()}", written)


def _check_script(text, meta: dict, shown) -> str:
    """check_script: the script read the way the page reads it."""
    if not isinstance(text, str):
        raise ValueError("script is the script's text")
    written = script_of(text)
    if not written.strip():
        return "refused: there is no script line in that"
    try:
        written, state = _script.read(_by_value(written, meta, shown), meta, shown)
        _fits(state, shown, meta)
        _unit_check(state, meta)
    except _script.ScriptError as exc:
        return f"refused: {exc}"
    return "accepted. It would set:\n" + _summary(state, meta)


def _number(tool: str, args: dict, meta: dict, current: str, viewer) -> str:
    """What a number tool answers: the viewer's number, with its units and the
    step, level and area it is for. The arguments are read as script lines, so
    a field, a label or a place means here what it means in a script."""
    def given(key):
        value = args.get(key)
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(v) for v in value)
        return "" if value is None else " ".join(str(value).split())

    if not given("var"):
        raise ValueError("var is the field to read")
    fields = {v["name"]: v for v in meta.get("variables", [])}

    def deepest(text: str) -> dict:
        """The field with the most levels that an expression reads."""
        read = [fields[w] for w in re.findall(r"[A-Za-z_]\w*", text) if w in fields]
        return max(read, key=lambda v: v.get("levels", 1), default={})

    asked = {key: given(key) for key in ("var", "time", "level", "region")}
    values = deepest(asked["var"]).get("level_values") or []
    try:
        # "850" is level 850 hPa to a model, where a script wants its number
        value = float(asked["level"] or "nan")
        if value >= len(values) and value in values:
            asked["level"] = str(list(values).index(value))
    except ValueError:
        pass                                   # "850 hPa": the script reads it
    lines = [f"{key} = {said}" for key, said in asked.items() if said]
    _, state = _script.read("\n".join(lines) + "\n", meta, None)
    var = state.get("var")
    if not var or "ask" in state:
        raise ValueError(f"{given('var')!r} is not a field to read")
    try:
        view = _script.resolve(_script.parse(current), meta) if current.strip() else {}
    except _script.ScriptError:
        view = {}
    deep = deepest(var)
    count = deep.get("levels", 1)

    step = state.get("time")
    step = int((view.get("time") or 0) if step is None else step)
    level = state.get("level")
    if level is None:
        level = view.get("level") or 0
        level = level if level < count else 0
    level = int(level)
    if level >= count:
        raise ValueError(f"level {level} is outside {var}'s {count} level(s), "
                         f"numbered from 0")

    labels = meta.get("labels") or []
    at = [f"step {step}" + (f" ({labels[step]})" if 0 <= step < len(labels) else "")]
    if count > 1:
        values = deep.get("level_values") or []
        at.append(f"level {level}" + (f" ({values[level]:g} {deep.get('level_units') or ''}"
                                      .rstrip() + ")" if level < len(values) else ""))
    units = fields[var].get("units") or "" if var in fields else ""
    if not units and var in fields:
        said = re.search(r"\[([^\]]+)\]\s*$", fields[var].get("label") or "")
        units = said[1] if said else ""

    def num(value) -> str:
        return "none" if value is None else f"{value:.6g} {units}".rstrip()

    if tool == "value_at":
        try:
            lon, lat = float(args["lon"]), float(args["lat"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("lon and lat are numbers, in degrees") from None
        got = viewer.probe(lon, lat, var, step, level)
        if got.get("cell", 0) < 0:
            return f"there is no data at lon {lon:g}, lat {lat:g}: outside the grid"
        value = got["value"]
        if value is None or value != value:
            return f"{var} has no value at lon {got['lon']:g}, lat {got['lat']:g}"
        return (f"{var} = {num(value)} at lon {got['lon']:g}, lat {got['lat']:g} "
                f"(the nearest point); {', '.join(at)}")

    box = state.get("region") or view.get("region") or meta.get("home")
    if not box:
        raise ValueError("region is needed: a place, or west, east, south, north")
    box = [float(v) for v in box]
    area = given("region") if state.get("region") else \
        "the area on screen" if view.get("region") else "the whole file"
    at.append(f"{area}, " + ", ".join(f"{v:g}" for v in box)
              + " (west, east, south, north)")
    if tool == "extreme":
        what = args.get("what")
        if what not in ("max", "min"):
            raise ValueError("what is max or min")
        got = viewer.extreme(var, step, level, box, what)
        return (f"the {'largest' if what == 'max' else 'smallest'} {var} is "
                f"{num(got['value'])} at lon {got['lon']:g}, lat {got['lat']:g}; "
                f"{', '.join(at)}")
    got = viewer.stats(var, step, level, box)
    if got.get("mean") is None:
        return f"{var} has no values there; {', '.join(at)}"
    return (f"{var}: mean {num(got['mean']['area_weighted'])} (weighted by area; "
            f"{num(got['mean']['unweighted'])} unweighted), standard deviation "
            f"{num(got['std']['area_weighted'])}, smallest {num(got['min'])}, largest "
            f"{num(got['max'])}, over {got['valid']} grid points with a value and "
            f"{got['missing']} without; {', '.join(at)}")


def _run_tool(call: dict, meta: dict, shown, current: str = "", viewer=None) -> str:
    """What a tool answers. A fault in the call is an answer too -- the model
    reads it and tries again -- never an exception."""
    try:
        args = _args(call["args"])
        if call["name"] == "describe_file":
            return _describe_file(meta)
        if call["name"] == "check_script":
            return _check_script(args.get("script"), meta, shown)
        if call["name"] in {t["name"] for t in _number_tools(viewer)}:
            try:
                return _number(call["name"], args, meta, current, viewer) + _SAY_IT
            except Exception as exc:             # the viewer's read, whatever it met
                return f"error: {exc or type(exc).__name__}"
    except ValueError as exc:
        return f"error: {exc}"
    return f"error: there is no tool {call['name']!r}; the tools are " \
           f"{', '.join(t['name'] for t in _offered(viewer))}"


ADVISOR_TOOL = {
    "name": "ask_advisor",
    "description": "Ask a more capable model for help. It sees the request, the file's "
                   "description and what the tools have said so far.",
    "parameters": {"type": "object", "required": ["question"], "properties": {
        "question": {"type": "string", "description": "what you are unsure of"}}}}

_ADVISOR_PROMPT = (
    "ask_advisor puts a question to a more capable model. Ask it before you answer "
    "when the request is unclear to you, when a script was refused and you do not see "
    "why, or when you are about to say that something cannot be done. Do not ask it "
    "about a plain request. Check a script it gives you with check_script.\n")

#: added to the second refusal, for the advisor that takes over: a request the
#: language cannot meet is refused however often it is written again
_TAKE_OVER = (
    " Two scripts have been refused, so the approach may be wrong, not only the "
    "spelling. Use only forms shown above. If the language has no form for this "
    "request, do not write a script: reply with one line starting `# ` that says "
    "what cannot be done and why.")

_ADVISE = (
    "\n\nYou are not answering the user yourself: a smaller model is, and it asks for "
    "your advice. Everything above is what it was told, and the rules above hold for "
    "the script it has to write. Answer its question in a few sentences; where a "
    "script is the answer, give the exact lines. It does whatever you mention, so "
    "mention one way only, with no conditions and no alternatives. If the request "
    "cannot be met, say that and why, and nothing else. Use only numbers the tools "
    "have given.\n")


def _offered(viewer, advised: bool = False) -> list[dict]:
    """The tools of one run: the three every run has, the viewer's numbers, and
    the advisor where one is named."""
    return TOOLS[:-1] + _number_tools(viewer) + [ADVISOR_TOOL] * advised + TOOLS[-1:]


def _advice(cfg: dict, args, messages: list[dict], log: list[dict]) -> str:
    """What the advisor says to a question, or why there is no advice. It is
    sent the conversation as the first model has it, with the tool calls so
    far written out, so any provider's model can read another's."""
    advisor = _advisor(cfg)
    if sum(t.get("tool") == "ask_advisor" for t in log) >= MAX_ADVICE:
        return "error: the advisor has been asked enough; finish with what you have"
    try:
        question = _args(args).get("question")
    except ValueError as exc:
        return f"error: {exc}"
    if not isinstance(question, str) or not question.strip():
        return "error: question is what to ask"
    done = "\n".join(f"- {t['tool']}({json.dumps(t['args'], ensure_ascii=False)}): "
                     f"{t['result']}" for t in log if "result" in t)
    work = [dict(m) for m in messages]
    work[0]["content"] += _ADVISE
    work[-1]["content"] += (f"\n\nTools called so far:\n{done}" if done else "") + \
        f"\n\nThe smaller model asks you: {question.strip()}"
    try:
        said = _send(advisor, work)["text"].strip()
    except ChatError as exc:
        return f"error: no advice: {exc}"
    return f"The advisor says:\n{said}" if said else "error: the advisor said nothing"


def _tool_list(provider: str, tools: list[dict]) -> list[dict]:
    if provider == "anthropic":
        return [{"name": t["name"], "description": t["description"],
                 "input_schema": t["parameters"]} for t in tools]
    return [{"type": "function", "function": t} for t in tools]


def _as_wire(provider: str, messages: list[dict]) -> list[dict]:
    """The turns so far -- {"role", "content"}, an assistant's "calls" and a
    tool's "id" and "name" -- in the shape one provider's API takes."""
    out: list[dict] = []
    for m in messages:
        if m["role"] == "assistant" and m.get("calls"):
            calls = m["calls"]
            if provider == "anthropic":
                blocks = [{"type": "text", "text": m["content"]}] if m["content"] else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"],
                            "input": c["args"]} for c in calls]
                out.append({"role": "assistant", "content": blocks})
            elif provider == "openai":
                out.append({"role": "assistant", "content": m["content"] or None,
                            "tool_calls": [
                                {"id": c["id"], "type": "function",
                                 "function": {"name": c["name"],
                                              "arguments": json.dumps(c["args"])}}
                                for c in calls]})
            else:
                out.append({"role": "assistant", "content": m["content"],
                            "tool_calls": [{"function": {"name": c["name"],
                                                         "arguments": c["args"]}}
                                           for c in calls]})
        elif m["role"] == "tool":
            if provider == "anthropic":
                block = {"type": "tool_result", "tool_use_id": m["id"],
                         "content": m["content"]}
                last = out[-1]["content"] if out and out[-1]["role"] == "user" else None
                if isinstance(last, list):
                    last.append(block)                   # results go in one turn
                else:
                    out.append({"role": "user", "content": [block]})
            elif provider == "openai":
                out.append({"role": "tool", "tool_call_id": m["id"],
                            "content": m["content"]})
            else:
                out.append({"role": "tool", "tool_name": m["name"],
                            "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _given(args) -> str:
    """The final script from apply's arguments, with its message as a `# ` line.
    Raises ValueError for arguments that are not a script."""
    args = _args(args)
    text, note = args.get("script"), args.get("message")
    if not isinstance(text, str) or not isinstance(note, (str, type(None))):
        raise ValueError("apply takes script and message as text")
    return text.rstrip() + ("\n# " + " ".join(note.split()) if note else "")


def _agent(cfg: dict, messages: list[dict], meta: dict, record: dict, shown,
           current: str = "", viewer=None, talk=_talk) -> str | None:
    """Let the model call tools until it ends the run: its final reply, as
    text, or None when it was still calling tools after `steps` rounds."""
    facts = _facts(meta, messages)

    def made_up(reply: str) -> str:
        """What to tell a model whose answer has a number nobody read, once."""
        found = [] if "unread" in record else _unread(reply, facts, record)
        if not found:
            return ""
        record["unread"] = found
        return _NOT_READ.format(numbers=", ".join(found), how=(
            f"Read it with {' or '.join(names)}. " if names else ""))

    work = [dict(m) for m in messages]
    tools = _offered(viewer, bool(cfg.get("advisor")))
    names = [t["name"] for t in _number_tools(viewer)]
    if "box_stats" in names:
        work[0]["content"] = work[0]["content"].replace(_NO_AVERAGE, _NO_AVERAGE_MAP)
    work[0]["content"] += _AGENT_PROMPT
    if names:
        work[0]["content"] += _NUMBERS_PROMPT.format(names=", ".join(names))
    told = [dict(m) for m in work]
    if cfg.get("advisor"):
        work[0]["content"] += _ADVISOR_PROMPT
    log = record["tools"] = []
    nudged = False
    refusals: set[str] = set()
    stepped_in = False
    for turn in range(1, cfg.get("steps", DEFAULT_STEPS) + 1):
        got = talk(cfg, work, tools)
        if not got["calls"] and not got["text"].strip():
            # a reasoning model that thought and said nothing -- gpt-oss does
            # this now and then: ask again, which spends one of the steps
            log.append({"turn": turn, "empty": True})
            continue
        if not got["calls"] and not nudged and _only_describes(got["text"]):
            # "I will set the level to 850 hPa..." and nothing done: small
            # models stop there. One nudge, then the reply is taken as it is
            nudged = True
            log.append({"turn": turn, "nudge": True})
            work += [{"role": "assistant", "content": got["text"]},
                     {"role": "user", "content": _NUDGE_AGENT}]
            continue
        if not got["calls"]:
            if told_off := made_up(got["text"]):
                work += [{"role": "assistant", "content": got["text"]},
                         {"role": "user", "content": told_off}]
                continue
            return got["text"]
        for call in got["calls"]:
            try:
                call["args"] = _args(call["args"])
            except ValueError:
                pass                          # left as sent; the tool refuses it
        # what is sent back as the model's own turn has its arguments as an object
        work.append({"role": "assistant", "content": got["text"], "calls": [
            {**c, "args": c["args"] if isinstance(c["args"], dict) else {}}
            for c in got["calls"]]})
        for call in got["calls"]:
            if call["name"] == "apply":
                try:
                    reply = _given(call["args"])
                except ValueError as exc:
                    result = f"error: {exc}"
                else:
                    if not (told_off := made_up(reply)):
                        log.append({"turn": turn, "tool": "apply", "args": call["args"]})
                        return reply
                    result = f"error: {told_off}"
            elif call["name"] == "ask_advisor" and cfg.get("advisor"):
                result = _advice(cfg, call["args"], told, log)
            else:
                result = _run_tool(call, meta, shown, current, viewer)
            log.append({"turn": turn, "tool": call["name"], "args": call["args"],
                        "result": result})
            if call["name"] == "check_script" and result.startswith("refused"):
                if result in refusals and cfg.get("advisor") and not stepped_in:
                    # the same refusal twice: small models seldom ask by themselves
                    stepped_in = True
                    question = {"question": f"My script was {result}\nThis came back "
                                            "twice. What exactly should I write?"}
                    advice = _advice(cfg, question, told, log)
                    log.append({"turn": turn, "tool": "ask_advisor", "args": question,
                                "result": advice, "by_itself": True})
                    if not advice.startswith("error: "):
                        result += "\n\n" + advice
                refusals.add(result)
            work.append({"role": "tool", "id": call["id"], "name": call["name"],
                         "content": result})
    return None

#: What a model that only described what it would do is told, once.
_NUDGE_AGENT = ("That describes what you will do, but does nothing yet. Write the "
                "script now: call check_script with it, then apply. Or reply with "
                "one line starting `# ` that says why there is no script.")
_NUDGE = ("That describes what you will do, but does nothing yet. Reply with the "
          "script lines now, or with one line starting `# ` that says why there "
          "is no script.")


#: a number in a reply; "2D" and "t2m" are words
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![\d]|-?d\b)"
                     r"(?!\s+(?:levels?|(?:time )?steps?|times|fields?|layers?|lines?)\b)",
                     re.I)


def _facts(meta: dict, messages: list[dict]) -> str:
    """What the model was given that a number may come from: the file, the
    conversation, the view. Not the language's own examples."""
    return "\n".join([_describe_file(meta), *map(str, meta.get("labels") or []), "273.15",
                      *(m["content"] for m in messages if m["role"] != "system")])


def _unread(reply: str, facts: str, record: dict) -> list[str]:
    """The numbers in an answer with no script that nobody read: not among
    `facts`, in a run where no number tool gave one. A value a tool did give
    may be rounded, converted or subtracted, so then all are taken."""
    if any(line[0] not in "#!" for line in script_of(reply).splitlines()):
        return []
    tools = {t["name"] for t in NUMBER_TOOLS.values()}
    if any(t.get("tool") in tools and not str(t.get("result")).startswith("error: ")
           for t in record.get("tools", [])):
        return []

    def numbers(text):
        return _NUMBER.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", text))

    given = {float(n) for n in numbers(facts)}
    known = given | {k * 100 for k in given} | {k / 100 for k in given}       # Pa, hPa

    def told(said: str) -> bool:
        n = float(said)
        places = len(said.partition(".")[2]) if "e" not in said.lower() else 9
        return any(abs(n - k) <= 1e-9 * max(1.0, k) for k in known) \
            or any(round(k, places) == n for k in given)

    return [n for n in numbers(reply) if not told(n)]


_NOT_READ = ("No tool gave you this number: {numbers}. Never state a value you have not "
             "read from the file. {how}Otherwise reply with one line starting `# ` that "
             "says it cannot be answered here, with no number in it.")


def _only_describes(reply: str) -> bool:
    """Whether a reply is prose about what the model will do: words, but no
    script line and no `# ` line saying it cannot."""
    text = reply.strip()
    if not text or text.startswith(("#", "!")):
        return False
    return not [line for line in script_of(text).splitlines()
                if line and line[0] not in "#!"]


def script_of(reply: str) -> str:
    """The script in a model's reply: what is inside a code fence if it used
    one, and otherwise the reply without the lines that are plainly prose."""
    lines = reply.strip().splitlines()
    fences = [i for i, line in enumerate(lines) if line.strip().startswith("```")]
    if len(fences) >= 2:
        lines = lines[fences[0] + 1:fences[1]]
    kept, depth = [], 0
    for line in lines:
        text = line.strip()
        if not text:
            continue
        # inside an open bracket a line is the rest of a call, whatever it holds
        if depth > 0 or text[0] in "#!" or "=" in text or _CALLS.match(text):
            kept.append(text)
            depth += text.count("(") + text.count("[") - text.count(")") - text.count("]")
    return "\n".join(kept) + ("\n" if kept else "")


#: How many earlier requests go with a new one.
MAX_HISTORY = 6


def ask(text: str, meta: dict, current: str = "", cfg: dict | None = None,
        post=_post, history=None, record: dict | None = None, viewer=None,
        mode: str = "") -> dict:
    """See `_ask`. The answer also carries "ran": the data the view reads
    once the script is applied, as xarray code (the viewer's transcript), so the
    user sees what was done in the language it follows."""
    got = _ask(text, meta, current, cfg, post, history, record, viewer, mode)
    ran = _ran(current, got["state"], meta)
    if ran:
        got["ran"] = ran
        if record is not None:
            record["ran"] = ran
    return got


def _ran(current: str, state: dict, meta: dict) -> str:
    """The whole view after `state` is applied to the one on screen, as
    xarray code; empty when it reads no field."""
    from ._host import transcript

    try:
        view = _script.resolve(_script.parse(current), meta) if current.strip() else {}
    except _script.ScriptError:
        view = {}
    view = {**view, **{k: v for k, v in state.items() if v is not None or k == "var"}}
    if "ask" not in state:
        view.pop("ask", None)           # a question is asked once, not kept
    if "point" not in state:
        view.pop("point", None)
    return transcript.spell(view, meta)


def _ask(text: str, meta: dict, current: str = "", cfg: dict | None = None,
         post=_post, history=None, record: dict | None = None, viewer=None,
         mode: str = "") -> dict:
    """The script for `text`, checked against the file `meta` describes.

    `current` is the view on screen, as a script, so a request such as
    "the same, but zoomed on Africa" has something to mean; `history` is the
    earlier requests of this conversation and what was answered, as
    [{"request": ..., "reply": ...}], so that "no, the other one" does. Returns
    {"script": the text, "state": what the viewer's `script.resolve` made of it}; a
    request that is a script already is applied as written, with no model
    asked, and the answer says so with "direct": True; so is one code reads
    whole (ncchat.parse), with "parsed": True as well.
    Raises ChatError when there is no usable script after one retry.
    `record`, when given, is filled with what is logged: the rounds, the
    tool calls of an agent run, the outcome. `viewer`, when given, is the open
    file's: an agent run may read numbers from it (NUMBER_TOOLS).
    """
    text = " ".join(text.split())
    if not text:
        raise ChatError("ask for a view in a sentence")
    if len(text) > MAX_TEXT:
        raise ChatError(f"a request is at most {MAX_TEXT} characters")
    got, unread = _direct(text, meta, current), []
    if got is None:
        got = _by_code(text, meta, current, history, viewer)
    if got is None:
        got, unread = _parsed(text, meta, current)
    if got is not None:
        record = record if record is not None else {}
        record.update({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                       "file": meta.get("file"), "request": text, "view": current.strip(),
                       "parsed" if got.get("parsed") else "direct": True,
                       "script": got["script"]})
        try:
            cfg = load_config() if cfg is None else cfg
        except ChatError:
            cfg = None                  # whether it wants a log cannot be read
        if cfg is not None:
            _log(cfg, record)
        return got
    # asked before any model: a click then needs none
    _ask_which(text, meta, current)
    if cfg is None:
        cfg = load_config()
    if cfg is not None:
        cfg = _in_mode(cfg, mode)
    if cfg is None:
        # with no model, the requests ncchat reads itself are still answered
        raise ChatError(f"ncchat could not read this itself ({'; '.join(unread)}), and "
                        f"no model is configured to ask: name one in the model form "
                        f"below", kind="said")
    asked = text if not current.strip() else \
        f"The view now:\n{current.strip()}\n\nRequest: {text}"
    for named in (_named_places(text), _named_levels(text, meta),
                  _named_features(text, meta), _named_fields(text, meta),
                  _named_view(text, meta, _shown(current, meta), current)):
        if named:
            asked += "\n\n" + named
    messages = [{"role": "system", "content": system_prompt(meta)}]
    said = [h for h in (history if isinstance(history, list) else [])
            if isinstance(h, dict)
            and isinstance(h.get("request"), str) and isinstance(h.get("reply"), str)]
    for turn in said[-MAX_HISTORY:]:
        messages += [{"role": "user", "content": turn["request"][:MAX_TEXT]},
                     {"role": "assistant", "content": turn["reply"][:2000]}]
    messages.append({"role": "user", "content": asked})
    cfg = dict(cfg)
    record = record if record is not None else {}
    shown = _shown(current, meta)
    taught = _taught(cfg, text, meta, shown, record)
    if taught:
        messages[-1]["content"] += "\n\n" + taught
    record.update({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "model": cfg["model"],
                   "provider": cfg.get("provider", "ollama"),
                   "file": meta.get("file"), "request": text, "view": current.strip(),
                   "system": messages[0]["content"],
                   "history": said[-MAX_HISTORY:], "rounds": []})
    real = post is _post                     # not a stand-in for the model
    try:
        if cfg.get("agent") and real:
            record["agent"] = True
            try:
                reply = _agent(cfg, messages, meta, record, shown, current, viewer)
            except ChatError as exc:
                # a model that takes no tools is asked the one-shot way
                if exc.kind != "no_tools":
                    raise
                record["no_tools"], reply = str(exc), None
            if reply is not None:
                # the run's last word is the first reply; a retry is one-shot
                first = [reply]

                def post(c, m):
                    return first.pop(0) if first else _post(c, m)
            elif "no_tools" not in record:
                record["exhausted"] = True   # out of steps: ask the one-shot way
        try:
            return _rounds(cfg, messages, meta, post, record, shown,
                           any(t.get("nudge") for t in record.get("tools", [])))
        except ChatError as exc:
            advisor = _advisor(cfg) if real else None
            if exc.kind != "refused" or advisor is None:
                raise
            # refused twice: the advisor writes it, from the same conversation,
            # the refusals included. If it cannot, the refusal stands
            record["advisor"] = advisor["model"]
            messages[-1]["content"] += _TAKE_OVER
            try:
                got = _rounds(advisor, messages, meta, _post, record, shown)
            except ChatError as also:
                if also.kind == "said":
                    raise
                record["advisor_error"] = str(also)
                raise exc from None
            return {**got, "by": advisor["model"]}
    except ChatError as exc:
        record["error"], record["outcome"] = str(exc), exc.kind
        raise
    finally:
        if cfg.get("think_cut"):
            record["think_cut"] = True
        _log(cfg, record)
        _remember(cfg, record)


def _remember(cfg: dict, record: dict) -> None:
    from . import cookbook

    cookbook.remember(_mistakes_path(cfg), record)


def _named_places(text: str) -> str:
    """The places a request names, looked up in gmpas's gazetteer and said as
    facts, so the model need not know where they are."""
    from ._host import places

    lines = []
    named = list(places.find(text))
    aside = [n for n, f in named if len(f) == 1 and _beside(text, n, f[0])]
    for name, found in named:
        beside = _beside(text, name, found[0]) if len(found) == 1 else ""
        if beside:
            lines.append(beside)
        elif aside and len(found) == 1 and re.search(r"\((ocean|sea)\)", found[0][1]):
            lines.append(f'  "{name}" is meant only where it is beside "{aside[0]}": '
                         f"use that box, not the whole of it")
        elif len(found) == 1:
            box, label = found[0]
            lines.append(f'  "{name}" is {label}: view(region="{name}") = '
                         + ", ".join(f"{v:g}" for v in box))
        else:
            lines.append(f'  "{name}" could be ' + " or ".join(
                f'{label} (view(region="{label.lower()}"))' for _, label in found)
                + "; if the request does not say which, ask in one `# ` line")
    return ("Places named in the request (gmpas's gazetteer):\n" + "\n".join(lines)) \
        if lines else ""


def _beside(text: str, name: str, found: tuple) -> str:
    """"south of Australia" is not Australia: the fact that says so, with a box
    next to the place, or "" when the request does not put it that way. "In
    the south of France" is a part of France, and is left to the model."""
    hit = re.search(r"\b(?<!in the )(north|south|east|west)(?:\s+coast)?\s+(?:of|from)"
                    rf"\s+(?:the\s+)?{re.escape(name)}\b", text, re.I)
    if not hit:
        return ""
    side = hit[1].lower()
    (w, e, s, n), label = found
    far = 25 if side in ("north", "south") else 20
    box = {"south": (w, e, max(-90, s - far), s), "north": (w, e, n, min(90, n + far)),
           "west": (w - far, w, s, n), "east": (e, e + far, s, n)}[side]
    return (f'  "{hit[0]}" is beyond the {side} edge of {label}, not {label} itself: '
            f"for example view(region=({', '.join(f'{v:g}' for v in box)})). A sea or "
            f"ocean named with it means only the part there, not its whole box")


#: "12 colour steps", "8 discrete bands"
_STEPS_SAID = re.compile(r"\b(\d{1,3})\s+(?:discrete\s+)?(?:colou?r\s+)?"
                         r"(?:steps|bands|colou?rs)\b", re.I)


#: words too general to point at one field by themselves
_GENERAL = set("""sea ocean land surface level mean total layer water air height
temperature pressure rate flux depth top bottom maximum minimum value map field
zonal meridional northward eastward area fraction""".split())


def _named_fields(text: str, meta: dict) -> str:
    """The fields a request's words point at, where only one field fits them:
    "mixed layer depth" is h_oml. A guess the words do not settle is not made."""
    from ._host import places
    from .parse import ABBREV, SAME, STOP, _norm, _words, best_field

    said = text.lower()
    for name, _ in places.find(text):
        said = said.replace(name.lower(), " , ")
    lines, used = [], set()
    words = _norm(said).split()
    for size in range(min(6, len(words)), 0, -1):
        for i in range(len(words) - size + 1):
            span = words[i:i + size]
            if used & set(range(i, i + size)) or span[0] in STOP or span[-1] in STOP:
                continue
            if size == 1 and (span[0] in _GENERAL or len(span[0]) < 3):
                continue
            name = best_field(" ".join(span), meta)
            # one word alone is taken on a loose spelling only when it is long:
            # "temprature" is temperature, but "around" is not ground
            if name and size == 1 and len(span[0]) < 8 and span[0] not in ABBREV:
                label = next(v.get("label", "") for v in meta["variables"]
                             if v["name"] == name)
                exact = {name.lower(), *_words(_norm(label))}
                if SAME.get(span[0], span[0]) not in exact:
                    name = None
            if name:
                used.update(range(i, i + size))
                if " ".join(span) != name.lower():
                    lines.append(f'  "{" ".join(span)}" is the field {name}')
    return ("Fields the request's words fit (check they are what is meant):\n"
            + "\n".join(lines)) if lines else ""


_DEG = r"(\d{1,3}(?:\.\d+)?)\s*(?:deg(?:rees)?|°)?\s*"
#: "60E-100E, 0-30N"
_BOX_SAID = re.compile(rf"{_DEG}([EW])?\s*(?:to|-|–)\s*{_DEG}([EW])\b\s*[,;]?\s*"
                       rf"(?:and\s+)?{_DEG}([NS])?\s*(?:to|-|–)\s*{_DEG}([NS])\b", re.I)
#: a colour range: "0 to 3 m", "range 10-40"
_COLOUR_SAID = re.compile(
    r"(?:\b(?:range|from|between|scale)\s+(-?\d+(?:\.\d+)?)\s*(?:to|-|–|and)\s*"
    r"(-?\d+(?:\.\d+)?))|(?:(?<![\w.])(-?\d+(?:\.\d+)?)\s*(?:to|-|–)\s*"
    r"(\d+(?:\.\d+)?)\s*(?:m|mm|k|m/s|°c|degc)(?![\w/]))", re.I)


#: "the centre of the scene": the middle of the view on screen, not of the file.
_CENTRE_SAID = re.compile(
    r"\b(?:cent(?:re|er)|middle|mid-?point)\s+of\s+(?:the\s+|this\s+)?(?:scene|view|"
    r"screen|map|plot|figure|picture|image|box|window|domain)\b|"
    r"\b(?:scene|view|map|plot|screen|box)\s+cent(?:re|er)\b", re.I)


def _named_view(text: str, meta: dict, shown=None, current: str = "") -> str:
    """Projections, coordinates, colour ranges and units said in words, as the
    lines that do them."""
    from ._host import places

    lines = []
    low = text.lower()
    have = meta.get("projections") or []

    def proj(name, more=""):
        if name in have or name == "lonlat":
            lines.append(f'  the projection asked for is view(proj="{name}"{more})')

    if re.search(r"\b(orthographic|globe view|(?:on|as) a globe)\b", low):
        centre = ""
        found = places.find(text)
        if len(found) == 1 and len(found[0][1]) == 1:
            w, e, s, n = found[0][1][0][0]
            centre = f", lon0={(w + e) / 2:.0f}, lat0={(s + n) / 2:.0f}"
        if re.search(r"\bsouth pole\b", low):
            centre = ", lon0=0, lat0=-90"
        proj("Orthographic", centre)
    elif re.search(r"\b(south pol(?:e|ar)|antarctic(?:a)? (?:stereo|view))", low):
        proj("SouthPolarStereo")
    elif re.search(r"\b(north pol(?:e|ar)|ar[c]?tic (?:stereo|view))", low):
        proj("NorthPolarStereo")
    if "lambert" in low:
        proj("LambertConformal")
    centred = re.search(r"\bcent(?:re|er)(?:d)?\b[^.;]{0,12}?\b(\d{1,3})\s*([ew])\b", low)
    for name in ("Robinson", "Mollweide", "EqualEarth", "Mercator"):
        if name.lower() in low and centred:
            lon = int(centred[1]) * (-1 if centred[2] == "w" else 1)
            proj(name, f", lon0={lon}")
    if re.search(r"\b(plain|flat|normal|regular)\b[\w\s-]{0,12}\b(map|lat[ -]?lon)|"
                 r"\bback to\b[\w\s]{0,10}\blat[ -]?lon", low):
        proj("lonlat")

    hit = _BOX_SAID.search(text)
    if hit:
        def signed(value, side, other):
            return -float(value) if (side or other).lower() in ("w", "s") else float(value)

        w, e = signed(hit[1], hit[2], hit[4]), signed(hit[3], hit[4], hit[4])
        so, no = signed(hit[5], hit[6], hit[8]), signed(hit[7], hit[8], hit[8])
        lines.append(f'  "{hit[0]}" is view(region=({w:g}, {e:g}, {so:g}, {no:g}))')
    else:
        hit = _COLOUR_SAID.search(text)
        if hit:
            lo, hi = hit[1] or hit[3], hit[2] or hit[4]
            lines.append(f'  "{hit[0]}" is the colour range: vmin = {lo} and vmax = {hi}')
    if re.search(r"\b(celsius|centigrade|degc|deg c)\b|°c\b|\bin c\b", low):
        fields = {v["name"]: v for v in meta.get("variables", [])}
        named = [n for n in re.findall(r"[A-Za-z_]\w*", text) if n in fields] \
            or ([shown] if shown in fields else list(fields))
        kinds = {_temperature_kind(_units_of(fields[n])) for n in named} - {""}
        if kinds == {"k"}:
            lines.append("  Celsius is the field minus 273.15, for a field in K: "
                         "`var = <field> - 273.15`, and any range is then in °C")
        elif kinds == {"c"}:
            lines.append("  The field is already in °C: use it as it is, subtract nothing")
    if _CENTRE_SAID.search(text):
        box = None
        try:
            box = _script.resolve(_script.parse(current), meta).get("region") \
                if current.strip() else None
        except _script.ScriptError:
            pass
        box = box if isinstance(box, (list, tuple)) and len(box) == 4 else meta.get("home")
        if box and len(box) == 4:
            w, e, so, no = (float(x) for x in box)
            lon = (w + e) / 2            # a view never crosses the dateline
            lines.append(f"  the centre of the view on screen is lon={lon:g}, lat="
                         f"{(so + no) / 2:g}: for a point at the centre, write these "
                         f"numbers, as in profile(<field>, lon={lon:g}, lat="
                         f"{(so + no) / 2:g})")
    return ("Said in the request, as script:\n" + "\n".join(lines)) if lines else ""


#: State or province boundaries asked for in words: "state borders" reads
#: as borders() to a model, which draws only the lines between countries.
_STATES_SAID = re.compile(r"\b(state|states|province|provinces|provincial|county|"
                          r"counties|admin(?:istrative)?)\b[\w\s-]{0,12}?\b(border|"
                          r"borders|boundary|boundaries|lines|outlines)\b", re.I)


def _named_features(text: str, meta: dict) -> str:
    """What a request names that a model mistakes for something else, said as
    the line that does it."""
    lines = []
    hit = _STATES_SAID.search(text)
    if hit:
        lines.append(f'  "{hit[0]}" is states(), the lines between states and '
                     f"provinces; borders() is only between countries")
    hit = re.search(r"\bequal[- ]area\b", text, re.I)
    if hit and "EqualEarth" in (meta.get("projections") or []):
        lines.append(f'  "{hit[0]}" is view(proj="EqualEarth"); Robinson is not '
                     f"equal-area")
    hit = _STEPS_SAID.search(text)
    if hit:
        lines.append(f'  "{hit[0]}" is the line `levels = {hit[1]}`, which keeps the '
                     f"palette")
    return ("Named in the request:\n" + "\n".join(lines)) if lines else ""


#: A pressure in a request: a number and its unit, or a bare number that is
#: one of the file's levels ("wind at 850"). Not a step, a time or a year.
_PRESSURE_SAID = re.compile(
    r"(?<![\w.])(\d{1,6}(?:\.\d+)?)\s*(hpa|mb|mbar|millibars?|hectopascals?|pa)?"
    r"(?![\w.]*\s*(?:h\b|hours?|hrs?|days?|steps?|utc|z\b|km|m\b|%|k\b|deg|°))", re.I)


#: A level asked for as "the surface": the one nearest the ground, which on a
#: pressure axis is its largest value, wherever the file lists it.
_SURFACE_SAID = re.compile(
    r"\b(?:surface|ground|bottom|lowest|first)[ -](?:level|layer)\b|"
    r"\b(?:lowest|bottom)\s+(?:model\s+|pressure\s+)?(?:level|layer)\b", re.I)


def _named_levels(text: str, meta: dict) -> str:
    """The pressure levels a request names, said as the line that picks each
    from this file -- "850 hPa is t.sel(pressure_level=850)" -- so the model
    copies a value instead of counting along the level list."""
    owners = {}
    for v in meta.get("variables", []):
        units = (v.get("level_units") or "").strip().lower()
        if v.get("level_values") and units in ("hpa", "mb", "mbar", "millibar", "pa"):
            owners.setdefault((v.get("dim") or "level", units), v)
    if not owners:
        return ""
    lines = []
    for hit in _PRESSURE_SAID.finditer(text):
        before = re.findall(r"[a-z]+", text[:hit.start()].lower())[-1:]
        if before and before[0] in ("step", "steps", "time", "index", "number", "no",
                                    "vmin", "vmax", "year") and not hit[2]:
            continue                     # "step 850", "vmax 850": not a pressure
        value, unit = float(hit[1]), (hit[2] or "").lower()
        hpa = value / 100 if unit == "pa" else value
        for (dim, units), v in owners.items():
            values = v["level_values"]
            axis_hpa = [x / 100 if units == "pa" else x for x in values]
            if not unit and hpa not in axis_hpa:
                continue                 # a bare number that is not a level
            said = f"{hit[1]} {hit[2] or 'hPa'}".strip()
            if hpa in axis_hpa:
                i = axis_hpa.index(hpa)
                lines.append(f'  "{said}" is <field>.sel({dim}={values[i]:g}), '
                             f"level {i} of {dim} ({values[i]:g} {v.get('level_units')})")
            elif min(axis_hpa) <= hpa <= max(axis_hpa):
                i = min(range(len(values)), key=lambda k: (abs(axis_hpa[k] - hpa),
                                                           -axis_hpa[k]))
                lines.append(f'  "{said}" is not a level of {dim}; the nearest is '
                             f"<field>.sel({dim}={values[i]:g}) "
                             f"({values[i]:g} {v.get('level_units')})")
            else:
                lines.append(f'  "{said}" is outside {dim}, which runs '
                             f"{max(axis_hpa):g} to {min(axis_hpa):g} hPa: say so")
            break
    if _SURFACE_SAID.search(text):
        for (dim, units), v in owners.items():
            values = v["level_values"]
            i = max(range(len(values)), key=lambda k: values[k])
            lines.append(f'  "surface level" is the level nearest the ground, the highest '
                         f"pressure on {dim}: <field>.isel({dim}={i}) "
                         f"({values[i]:g} {v.get('level_units')}); do not assume it "
                         f"is 1000 hPa or the first listed")
            break
    lines = list(dict.fromkeys(lines))
    return ("Levels named in the request (pick them by these values, not by "
            "counting):\n" + "\n".join(lines)) if lines else ""


def _direct(text: str, meta: dict, current: str) -> dict | None:
    """A request that is a script already -- `t.sel(plev=85000)`, `sst`,
    `view(proj="Mercator")` -- applied as written, with no model asked: or
    None, for words. Only a script that changes something counts, so a
    comment alone still goes to the model."""
    shown = _shown(current, meta)
    try:
        written, state = _script.read(_by_value(text, meta, shown), meta, shown)
        _fits(state, shown, meta)
    except _script.ScriptError:
        return None
    if not state:
        return None
    return {"script": _noted(written, state), "state": state, "direct": True}


def _checked(script: str, meta: dict, current: str) -> str | None:
    """`script` as it is applied, or None where the checker refuses it."""
    shown = _shown(current, meta)
    try:
        written, state = _script.read(script, meta, shown)
        _fits(state, shown, meta)
    except _script.ScriptError:
        return None
    return _noted(written, state) if state else None


def _by_code(text: str, meta: dict, current: str, history, viewer) -> dict | None:
    """Undo, what cannot be done, and going to where a field is largest
    (ncchat.direct): applied with no model, or None."""
    from . import direct

    said = direct.cannot(text)
    if said:
        raise ChatError(said, "said")
    for script in (direct.undo(text, current, history),
                   direct.go_to(text, meta, current, _shown(current, meta), viewer)):
        written = script and _checked(script, meta, current)
        if written:
            _, state = _script.read(written, meta, _shown(current, meta))
            return {"script": written, "state": state, "direct": True, "parsed": True}
    return None


def _ask_which(text: str, meta: dict, current: str) -> None:
    """Raises ChatError, kind "choose", when the request is clear but for one
    word or name that fits several things."""
    from . import direct

    def read(said: str) -> str | None:
        got = _parsed(said, meta, current)[0]
        return got and got["script"]

    found = direct.choices(text, meta, read)
    if found:
        failed = ChatError(found[0], "choose")
        failed.choices = found[1]
        raise failed


def _parsed(text: str, meta: dict, current: str) -> tuple[dict | None, list[str]]:
    """A request code reads whole -- "sst over Japan", "temperature at 850
    hPa, red to blue" -- applied with no model asked (ncchat.parse), and
    what it could not place: (None, words) for one it cannot read, or whose
    script the checker refuses."""
    from . import parse

    got = parse.read(text, meta, current)
    if got["why"]:
        return None, [got["why"]]
    if got["script"] is None:
        return None, ["not placed: " + (", ".join(got["leftover"]) or "anything")]
    shown = _shown(current, meta)
    try:
        written, state = _script.read(got["script"], meta, shown)
        _fits(state, shown, meta)
    except _script.ScriptError as exc:
        return None, [str(exc)]
    if not state:
        return None, ["it changes nothing"]
    return {"script": _noted(written, state), "state": state, "direct": True,
            "parsed": True}, []


def _shown(current: str, meta: dict):
    """The field the view on screen shows, when its script says so."""
    try:
        return _script.resolve(_script.parse(current), meta).get("var")
    except _script.ScriptError:
        return None


def _fits(state: dict, shown, meta: dict) -> None:
    """What a reply leaves to the view on screen must fit it too: a level set
    with no field named is a level of the field shown."""
    lev = state.get("level")
    fields = {v["name"]: v for v in meta.get("variables", [])}
    if lev is None or "var" in state or shown not in fields:
        return
    count = fields[shown].get("levels", 1)
    if lev >= count:
        raise _script.ScriptError(
            f"level: {lev} is outside {shown}'s {count} level(s), numbered from 0; "
            f"a level by its value is "
            f"{shown}.sel({fields[shown].get('dim') or 'level'}={lev})")


def _units_of(field: dict) -> str:
    """The units a field is in: its own `units`, else the [brackets] ending its label."""
    units = field.get("units") or ""
    if not units:
        hit = re.search(r"\[([^\]]+)\]\s*$", field.get("label") or "")
        units = hit[1] if hit else ""
    return units.strip()


def _temperature_kind(units: str) -> str:
    """"k" for kelvin, "c" for degrees Celsius, "" for anything else."""
    plain = re.sub(r"[\s_°]|degrees?", "", units.lower())
    return "c" if plain in ("c", "celsius", "degc", "degreec") else \
        "k" if plain in ("k", "kelvin") else ""


_KELVIN_OFFSET = re.compile(r"(?<![\d.])273(?:\.15)?(?!\.?\d)")


def _unit_check(state: dict, meta: dict) -> None:
    """A model's script that subtracts 273.15 from a field already in degrees
    Celsius is refused: the reader accepts it, and it draws a map of nonsense.
    Only what a model wrote is checked; a script the user typed is applied."""
    expr = state.get("var") or ""
    if not _KELVIN_OFFSET.search(expr):
        return
    fields = {v["name"]: v for v in meta.get("variables", [])}
    for name in re.findall(r"[A-Za-z_]\w*", expr):
        if name in fields and _temperature_kind(_units_of(fields[name])) == "c":
            raise _script.ScriptError(
                f"{name} is already in {_units_of(fields[name])}: use it as it is, "
                f"without 273.15")


def _noted(written: str, state: dict) -> str:
    """The script with what was taken in place of what was asked -- a nearest
    level -- said in `# ` lines, so the user reads it beside the script."""
    said = [f"# {note}\n" for note in state.get("notes", [])
            if f"# {note}" not in written]
    return written.rstrip("\n") + "\n" + "".join(said) if said else written


def _rounds(cfg, messages, meta, post, record, shown=None, nudged=False) -> dict:
    """The one-shot path, and the end of every other: a reply, checked, with
    one retry. `nudged` is whether this model has been told to act already."""
    problem = ""
    facts = _facts(meta, messages)
    attempt = 0
    while attempt < 2:
        attempt += 1
        reply = post(cfg, messages)
        turn = {"reply": reply}
        record["rounds"].append(turn)
        written = script_of(reply)
        settings = [line for line in written.splitlines() if line[0] not in "#!"]
        if not settings and not nudged and _only_describes(reply):
            # prose about what it will do, and nothing done: one nudge, which
            # does not use up the retry a refused script gets
            nudged = turn["nudged"] = True
            attempt -= 1
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": _NUDGE}]
            continue
        if not settings:
            said = written.strip().lstrip("#! ").strip() or reply.strip()[:200]
            if not said:             # nothing at all: a fault, not an answer
                raise ChatError("the model gave no answer", "server")
            found = _unread(reply, facts, record)
            if found and "unread" not in record:
                record["unread"] = found            # told once, as for prose
                attempt -= 1
                messages += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": _NOT_READ.format(
                                 numbers=", ".join(found), how="")}]
                continue
            if found:
                raise ChatError("the model gave a number it did not read from the file, "
                                "so its answer is not shown; ask for the value at a "
                                "place, or for the largest or smallest in an area",
                                "unread")
            raise ChatError(said, "said")
        try:
            written, state = _script.read(_by_value(written, meta, shown), meta, shown)
            _fits(state, shown, meta)
            _unit_check(state, meta)
        except _script.ScriptError as exc:
            problem = turn["refused"] = str(exc)
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content":
                          f"That script was refused: {problem}. Write it again, "
                          f"corrected, as script lines only."}]
            continue
        written = _noted(written, state)
        record["script"] = written
        return {"script": written, "state": state}
    raise ChatError(f"the model's script was refused twice: {problem}", "refused")
