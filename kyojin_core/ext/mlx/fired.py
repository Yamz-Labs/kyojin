"""Did a fast path run? Always-on counters per flag: `fire` (the fast path ran), `fb` (a guard kept the stock path, with its reason).

Inside an mx.compile region or a replay recording a count is taken at trace / record time only (once per signature), not per token."""
from __future__ import annotations

import sys

# one plain integer dict increment per site call, no sync, no array read
STATS: dict = {}


def fire(flag: str) -> None:
    """The fast path of `flag` ran (a python-side count: inside an mx.compile region / replay it counts at trace / record time, see the module doc)."""
    k = flag + ".fire"
    STATS[k] = STATS.get(k, 0) + 1


def fb(flag: str, reason: str) -> None:
    """The site of `flag` was reached and a guard kept the stock path, for `reason` (one counter per flag x reason; the first occurrence of each pair is logged)."""
    k = flag + ".fb." + reason
    n = STATS.get(k, 0)
    STATS[k] = n + 1
    if n == 0:
        print(f"[fired] {flag}: stock path, {reason}", file=sys.stderr, flush=True)
