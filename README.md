# ncchat

The chat panel for gmpas and ncvista: ask for a view in plain words. A model reached over HTTP (Ollama, an OpenAI-compatible server, or Anthropic) writes a script, which the viewer checks against the open file before anything is drawn.

Works in gmpas and in ncvista (0.12.0 or later). Install with `pip install "ncchat[gmpas]"` or `pip install "ncchat[ncvista]"`, or `pip install ncchat` beside a viewer already installed. See
https://github.com/nmathewa/gmpas-lib for gmpas and its documentation.

## A second model

A small local model can lean on a stronger one, named in `~/.config/gmpas/chat.conf`:

```
url         = http://127.0.0.1:11434
model       = gpt-oss:20b
advisor     = inkling-2-small:cloud
advisor_url = https://ollama.com
advisor_key = ...
```

The advisor is asked when the first model asks for help, when its script is refused twice, and not otherwise. It is sent the request, the file's description and any number read for the request, so with a cloud advisor those leave the machine.

## A thinking model that takes too long

With Ollama and `think = on`, a round that has not answered in 30 seconds is asked again without thinking. `think_limit = 60` in `chat.conf` changes the wait, and `think_limit = 0` removes it.

## Without a model

Plain requests are read by ncchat's own code. So are `undo that`, requests for what there is not (saving, animating, a zonal mean, a trend), and `zoom to the warmest spot`. When a word fits several fields, or a name several places, the panel shows a button for each.

With two models named, a dial in the panel chooses between them: `local` sends nothing off this machine, `cloud` sends each request to the model elsewhere, `auto` is chat.conf as written.

## Worked examples and past mistakes

A request close to a worked example is sent with it. Your own examples go in `~/.config/gmpas/cookbook.txt`; `src/ncchat/cookbook.txt` shows the form. Scripts the checker refused are kept in `~/.local/share/gmpas/chat-mistakes.md` and given back with similar requests. `examples = off` and `mistakes = off` in `chat.conf` turn these off.
