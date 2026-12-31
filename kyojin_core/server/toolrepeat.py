"""Tool-call repeat guard of a served chat reply (flag tool_repeat_guard). Pure Python, no model.

A model that copies its previous turn emits a tool call identical (name + arguments) to one already in the request history whose result is in
the context: the agent loops. With the flag on, the reply holds its tool-call events until the turn ends; when a call equals a history call
with a result, the turn is resampled once from the end of its text (thinking kept) with the repeated continuation excluded
(Sampling.ban: the n-th new token may not be the n-th token of the repeat while the new tokens still follow it); the second draw is surfaced as it is.
A request with no completed tool call in its history holds nothing: the guard costs nothing on a first turn. Off = the reply path of before."""
from __future__ import annotations

import json

from kyojin_core.ext.mlx import flags as _flags


def enabled() -> bool:
    return _flags.value("tool_repeat_guard") not in ("0", "")


def canon(args) -> str:
    """arguments (a JSON string or an object) -> one canonical text, so key order / spacing never hides a repeat"""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return args.strip()
    return json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def key(call: dict) -> tuple:
    f = call.get("function") or call
    return str(f.get("name") or ""), canon(f.get("arguments") if f.get("arguments") is not None else f.get("input") or {})


def history(messages) -> set:
    """{(name, canonical arguments)} of every assistant tool call of `messages` whose result (a later tool message) is in the context"""
    done, out = set(), set()
    for m in reversed(messages or ()):
        if not isinstance(m, dict):
            continue
        if m.get("role") in ("tool", "function"):
            done.add(m.get("tool_call_id") or "")
            done.add(None)                                     # a result without an id answers the call before it
        elif m.get("role") == "assistant":
            for c in m.get("tool_calls") or ():
                if isinstance(c, dict) and (c.get("id") in done or None in done and not c.get("id")):
                    out.add(key(c))
    return out


def repeated(calls, hist: set) -> bool:
    return any(key(c) in hist for c in calls)


class Watch:
    """per reply: every token pushed and where the tool-call section starts (the token after the last text or think-close of the turn)"""

    def __init__(self):
        self.gen: list = []
        self.start = 0

    def observe(self, tok: int, events, was_think: bool, now_think: bool) -> None:
        self.gen.append(int(tok))
        if (was_think and not now_think) or any(ev[0] in ("content", "reasoning") and ev[1] for ev in events):
            self.start = len(self.gen)

    def ban(self) -> tuple:
        return tuple(self.gen[self.start:])
