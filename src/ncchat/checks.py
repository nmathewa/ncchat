"""The form every check takes, and the check for numbers nobody read.

Like `client.py` this file stands alone, so another project can keep an
unmodified copy (note the ncchat commit it came from). Standard library only,
nothing of ncchat or a viewer.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    """What a check found. A serious one means the answer must not be used."""
    text: str
    serious: bool = True


@dataclass(frozen=True)
class Hook:
    """One named check. `facts(ctx)` gives lines to tell the model before it
    answers; `check(subject, meta)` gives Notes on what it wrote."""
    name: str
    section: str = ""
    facts: Callable[[dict], list[str]] | None = None
    check: Callable[..., list[Note]] | None = None


_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![\d]|-?d\b)"
                     r"(?!\s+(?:levels?|(?:time )?steps?|times|fields?|layers?|lines?)\b)",
                     re.I)


def unread_numbers(reply: str, facts: str) -> list[str]:
    """The numbers in `reply` that `facts` does not give, as written there. A
    given number may be rounded, or turned between Pa and hPa."""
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
