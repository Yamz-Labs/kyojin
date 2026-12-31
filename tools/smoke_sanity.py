"""Output-sanity checks for the smoke gate (CPU-only, no engine import).

A gate cell can look *faster* when the engine computes garbage (wrong expert ids,
stale buffers, early EOS). Speed deltas alone cannot catch that, so the smoke gate
asks every model for 32 greedy tokens on a fully determined prompt (a count) and
classifies how a dead server ended.
"""
from __future__ import annotations

import re

# Prompt sent by tools/smoke_matrix.sh; any sane LM continues the count.
SANITY_PROMPT = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,"
_NEXT = (13, 14, 15)

# Engine-side crashes (bad numerics or bad indexing) as opposed to infra deaths
# (OOM kill, lost GPU, port, signal from outside).
_CRASH_RX = re.compile(
    r"Traceback \(most recent call last\)|"
    r"\b(ValueError|IndexError|AssertionError|RuntimeError|KeyError|TypeError|FloatingPointError)\b|"
    r"illegal memory access|device-side assert|out of bounds|non-?negative|no negative elements|"
    r"\bnan\b|\binf\b",
    re.IGNORECASE,
)
_INFRA_RX = re.compile(
    r"out of memory|OOM|Killed|SIGKILL|signal 9|Address already in use|"
    r"hipErrorNoDevice|no CUDA-capable device|Metal device lost|ECONNRESET",
    re.IGNORECASE,
)


def sanity_verdict(text: str | None, error: str | None = None) -> dict:
    """Classify the 32-token greedy continuation of SANITY_PROMPT.

    ok=True  : the continuation contains 13, 14 and 15 in order (count continued).
    ok=False : the server answered but the text does not continue the count
               (garbage, empty output, repeated junk) -> correctness failure.
    ok=None  : the request itself failed (no answer) -> not judged here.
    """
    if error:
        return {"ok": None, "why": f"request: {error}"[:200], "text": ""}
    t = text or ""
    nums = [int(x) for x in re.findall(r"\d+", t)]
    i = 0
    for n in nums:
        if n == _NEXT[i]:
            i += 1
            if i == len(_NEXT):
                return {"ok": True, "why": "count continued", "text": t[:120]}
    why = "empty output" if not t.strip() else f"count not continued (numbers {nums[:8]})"
    return {"ok": False, "why": why, "text": t[:120]}


def crash_kind(srv_tail: list[str] | None) -> str:
    """'engine' when the dying server's log shows an engine-side error, 'infra' when it
    shows an infra cause, 'unknown' otherwise. Infra wins when both appear."""
    txt = "\n".join(srv_tail or [])
    if _INFRA_RX.search(txt):
        return "infra"
    if _CRASH_RX.search(txt):
        return "engine"
    return "unknown"


SUSPECT_GAIN = 0.20  # faster than baseline by more than this -> SUSPECT warning (not a verdict)
