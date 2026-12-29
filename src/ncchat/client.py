"""The model client: one round with a model over plain HTTP, whichever provider.

Ollama, any OpenAI-compatible server and Anthropic share one internal message
shape: {"role", "content"}, an assistant's "calls" and a tool's "id" and "name".
`request` builds the address, headers and body of one round in a provider's
shape, `answer` reads its reply back as {"text", "calls"}, and `send` does both,
asking again for a server that is busy and reporting every failure as a
`ChatError`. Standard library only; nothing here knows about a viewer.

The settings are a dict: `provider`, `url`, `model`, `key`, `timeout`, and for
Ollama `think` and `context`. What the model may do with the answer is up to the
caller; this module never runs it.

The file stands alone, so another project can keep an unmodified copy (note the
ncchat commit it came from): it imports nothing of ncchat or a viewer. A user
of it sets `KEY_ENV` and `SETTINGS_FILE`. `tests/test_client.py` is its
conformance test and can be copied with it.

Beyond the three fields above: a user message may carry `images`, a list of
base64 PNGs already sized by the caller; `retry_timeout` in the settings tries a
request that timed out once more; and every answer has `usage`, the tokens in
and out, with Ollama's load, prompt and generation seconds where it gives them.
"""

from __future__ import annotations

import json
import os
import re
import time

PROVIDERS = ("ollama", "openai", "anthropic")
ANTHROPIC_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"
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
#: seconds a local model may think before it is asked again without thinking;
#: chat.conf's `think_limit`, where 0 means no limit
THINK_LIMIT = 30.0
ON = ("on", "yes", "true", "1")
OFF = ("off", "no", "false", "0")
#: the environment variable holding the key when the settings give none
KEY_ENV = ""
#: returns the settings file's name, for the messages that say what to set
SETTINGS_FILE = lambda: "the settings file"                              # noqa: E731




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


def api_key(cfg: dict) -> str:
    if cfg.get("only_key"):        # the advisor's: $KEY_ENV is the first model's
        return cfg.get("key") or ""
    env = cfg.get("key_env", KEY_ENV)
    return cfg.get("key") or (os.environ.get(env) if env else "") or ""


def post(cfg: dict, messages: list[dict]) -> str:
    """One round with the model, no tools: the reply's text."""
    return send(cfg, messages)["text"]


def talk(cfg: dict, messages: list[dict], tools: list[dict]) -> dict:
    """One round with the model, `tools` on offer: {"text": ..., "calls":
    [{"id", "name", "args"}]}. Arguments that were not JSON come back as the
    text, for `_run_tool` to refuse."""
    return send(cfg, messages, tools)


def send(cfg: dict, messages: list[dict], tools: list[dict] | None = None) -> dict:
    """One round with the model over plain HTTP, whichever provider the
    configuration names: {"text", "calls", "usage"}.
    Every provider is a request built
    by `request` and an answer read by `answer`; nothing else differs.

    A server that refuses the tools themselves -- a model without tool use --
    is a ChatError of kind "no_tools", so the caller can ask again without."""
    provider = cfg.get("provider", "ollama")
    url, headers, body = request(cfg, provider, messages, tools)
    limit = think_limit(cfg, provider)
    try:
        # a thinking limit is not a stuck server: do not try the same thing twice
        got = post_json({**cfg, "timeout": limit, "retry_timeout": False} if limit
                        else cfg, url, headers, body)
    except ChatError as exc:
        if limit and getattr(exc, "timed_out", False):
            # too long at it: the same again without thinking, and no more
            # thinking for the rest of this request
            cfg["think"], cfg["think_cut"] = "off", True
            return send(cfg, messages, tools)
        if tools and exc.status == 400 and "tool" in str(exc).lower():
            raise ChatError(str(exc), "no_tools") from None
        raise
    check_context(got, body)
    try:
        return answer(provider, got)
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ChatError("the model server's answer had no message in it",
                        "server") from None


def think_limit(cfg: dict, provider: str) -> float | None:
    """How long this round may think before it is asked again without, or None
    where it is not thinking, or the whole timeout is no longer than that."""
    think = cfg.get("think", "").lower()
    if provider != "ollama" or not think or think in OFF:
        return None
    limit = float(cfg.get("think_limit", THINK_LIMIT))
    return limit if 0 < limit < cfg["timeout"] else None


def context_for(cfg: dict, messages: list[dict], tools: list[dict] | None) -> int:
    """The context to ask Ollama for: chat.conf's `context`, or enough for
    this request -- its characters over three, a rough count of tokens that
    errs high, plus room for the reply -- rounded up to a power of two."""
    if cfg.get("context"):
        return int(cfg["context"])
    chars = sum(len(str(m.get("content") or "")) for m in messages)
    if tools:
        chars += len(json.dumps(tools))
    think = cfg.get("think", "").lower()
    need = chars // 3 + (MAX_REPLY_TOKENS if think in OFF else
                         LONG_THINKING_TOKENS if think else THINKING_TOKENS)
    size = MIN_CONTEXT
    while size < need and size < MAX_CONTEXT:
        size *= 2
    return size


def check_context(got: dict, body: dict) -> None:
    """Say on the terminal when Ollama's prompt filled nearly all of the
    context it was given: what did not fit was dropped, without an error. So
    is an answer that ran out of it, which comes back cut short or empty."""
    import sys

    if isinstance(got, dict) and got.get("done_reason") == "length":
        print(f"ncchat: {body.get('model')} ran out of room before it finished its "
              f"answer; set a larger `context = ` in {SETTINGS_FILE()}", file=sys.stderr)

    used = got.get("prompt_eval_count") if isinstance(got, dict) else None
    size = ((body.get("options") or {}).get("num_ctx")) if isinstance(body, dict) else None
    if isinstance(used, int) and size and used >= CONTEXT_WARN * size:
        print(f"ncchat: the chat prompt used {used:,} of the model's {size:,}-token "
              f"context, so part of it may have been cut; set a larger "
              f"`context = ` in {SETTINGS_FILE()}", file=sys.stderr)


def request(cfg: dict, provider: str, messages: list[dict],
             tools: list[dict] | None) -> tuple[str, dict, dict]:
    """The address, headers and body of one round, in `provider`'s shape."""
    key = api_key(cfg)
    wire = as_wire(provider, messages)
    if provider == "anthropic":
        body = {"model": cfg["model"],
                "system": "\n\n".join(m["content"] for m in messages
                                       if m["role"] == "system"),
                "messages": [m for m in wire if m["role"] != "system"],
                # no temperature: current Claude models refuse a request with one
                "max_tokens": ANTHROPIC_REPLY_TOKENS}
        headers = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
        url = cfg["url"] + "/v1/messages"
    elif provider == "openai":
        body = {"model": cfg["model"], "messages": wire, "temperature": 0,
                "stream": False}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = cfg["url"] + "/chat/completions"
    else:
        options = {"temperature": 0, "num_ctx": context_for(cfg, messages, tools)}
        extra = {}
        think = cfg.get("think", "").lower()
        if think in OFF:
            extra["think"] = False
            options["num_predict"] = MAX_REPLY_TOKENS
        elif think:
            extra["think"] = True if think in ON else think
        body = {"model": cfg["model"], "messages": wire, "stream": False,
                "options": options, **extra}
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = cfg["url"] + "/api/chat"
    if tools:
        body["tools"] = tool_list(provider, tools)
    return url, headers, body


def answer(provider: str, got: dict) -> dict:
    """{"text", "calls", "usage"} from one provider's answer. A missing part
    raises KeyError, IndexError or TypeError, which `send` reports. A tool's name
    is text whatever was sent, for the caller to refuse."""
    if provider == "anthropic":
        blocks = got["content"]
        return {"text": "".join(b.get("text", "") for b in blocks
                                if b.get("type") == "text"),
                "calls": [{"id": b["id"], "name": str(b["name"]),
                           "args": b.get("input", {})}
                          for b in blocks if b.get("type") == "tool_use"],
                "usage": _usage(got.get("usage"), "input_tokens", "output_tokens")}
    if provider == "openai":
        message = got["choices"][0]["message"]
        usage = _usage(got.get("usage"), "prompt_tokens", "completion_tokens")
    else:
        message = got["message"]
        usage = _usage(got, "prompt_eval_count", "eval_count")
        for name, key in (("load_s", "load_duration"), ("prompt_s", "prompt_eval_duration"),
                          ("eval_s", "eval_duration")):
            if isinstance(got.get(key), (int, float)):
                usage[name] = got[key] / 1e9
    calls = [{"id": c.get("id") or f"call_{i}", "name": str(c["function"]["name"]),
              "args": c["function"].get("arguments") or {}}
             for i, c in enumerate(message.get("tool_calls") or [])]
    text = message.get("content") or ""
    if not isinstance(text, str):
        raise TypeError("the reply is not text")
    return {"text": text, "calls": calls, "usage": usage}


def _usage(given, asked: str, replied: str) -> dict:
    """Tokens in and out, 0 where the server does not say."""
    given = given if isinstance(given, dict) else {}
    return {"in": given.get(asked) or 0, "out": given.get(replied) or 0}


#: Answers worth asking again, after a pause: busy, or failing for a moment.
AGAIN = (429, 500, 502, 503, 504, 529)
#: How many times, and the pauses between, in seconds.
PAUSES = (1.0, 3.0)


def post_json(cfg: dict, url: str, headers: dict, body: dict) -> dict:
    """POST `body` as JSON and read the JSON answer; any failure is a ChatError.
    A busy or briefly failing server is asked again, twice at most. The key
    goes to `url` alone: not on to where a redirect points, nor into a message."""
    import urllib.error
    import urllib.request

    key = api_key(cfg)

    def shown(said: str) -> str:
        return shown_url(said.replace(key, "<key>") if key else said)

    data = json.dumps(body).encode()
    retried = False
    for pause in (*PAUSES, None):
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
            if exc.code in AGAIN and pause is not None:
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
            late = isinstance(getattr(exc, "reason", exc), TimeoutError)
            if late and cfg.get("retry_timeout") and not retried and pause is not None:
                retried = True              # once: a stuck reply, not a dead server
                continue
            failed = ChatError(f"no answer from the model server at "
                               f"{shown(cfg['url'])}: {shown(str(exc))}", "server")
            failed.timed_out = late
            raise failed from None
    raise AssertionError("unreachable")


def shown_url(text: str) -> str:
    """`text` with any user:password@ taken out of the addresses in it."""
    return re.sub(r"(\w+://)[^/@\s]*@", r"\1", text)




def tool_list(provider: str, tools: list[dict]) -> list[dict]:
    if provider == "anthropic":
        return [{"name": t["name"], "description": t["description"],
                 "input_schema": t["parameters"]} for t in tools]
    return [{"type": "function", "function": t} for t in tools]


def as_wire(provider: str, messages: list[dict]) -> list[dict]:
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
        elif m.get("images"):
            out.append(_with_images(provider, m))
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _with_images(provider: str, m: dict) -> dict:
    """A message with `images`, base64 PNGs, in the shape one provider takes."""
    pics = m["images"]
    if provider == "anthropic":
        return {"role": m["role"], "content": [
            *({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                           "data": b}} for b in pics),
            {"type": "text", "text": m["content"]}]}
    if provider == "openai":
        return {"role": m["role"], "content": [
            {"type": "text", "text": m["content"]},
            *({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}
              for b in pics)]}
    return {"role": m["role"], "content": m["content"], "images": pics}
