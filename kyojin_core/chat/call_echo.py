# SPDX-License-Identifier: MIT
"""The argument text of the tool calls this server emitted, given back to its own history.

A client may re-serialize a call before it sends it back (keys sorted, blanks dropped). The template then writes other tokens than the model
produced, so the next turn's prompt leaves the state the server holds at the first moved key and everything after it is read again (a state
that cannot be cut to any row goes back to its last kept point). A call whose JSON value is unchanged gets the emitted text back."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict

MAX_CHARS = 32 * 1024 * 1024        # argument text held, oldest call out first


def _value(args) -> str:
    """the JSON value of `args` (text or object) as one spelling: 1, 1.0 and true stay different"""
    return json.dumps(json.loads(args) if isinstance(args, str) else args, sort_keys=True)


class CallEcho:
    def __init__(self, max_chars: int = MAX_CHARS):
        self.max_chars, self.chars = max_chars, 0
        self.calls: OrderedDict = OrderedDict()          # call id -> the arguments as emitted
        self.lock = threading.Lock()

    def note(self, calls: list) -> None:
        """the calls of a finished reply ({"id", "function": {"arguments"}})"""
        with self.lock:
            for c in calls:
                cid, args = c["id"], c["function"]["arguments"]
                self.chars += len(args) - len(self.calls.pop(cid, ""))
                self.calls[cid] = args
            while self.chars > self.max_chars and self.calls:
                self.chars -= len(self.calls.popitem(last=False)[1])

    def _emitted(self, call):
        """`call` with its emitted argument text, or `call` itself (unknown id, edited value, not JSON)"""
        fn = call.get("function") if isinstance(call, dict) else None
        cid = call.get("id") if fn else None
        had = self.calls.get(cid) if isinstance(cid, str) else None
        if had is None or not isinstance(fn, dict) or fn.get("arguments") in (None, had):
            return call
        try:
            if _value(had) != _value(fn["arguments"]):
                return call
        except (TypeError, ValueError, RecursionError):
            return call
        return {**call, "function": {**fn, "arguments": had}}

    def restore(self, body: dict) -> dict:
        """`body` with the emitted text in its history (a copy only where something changes)"""
        msgs = body.get("messages")
        if not self.calls or not isinstance(msgs, list):
            return body
        out, changed = [], False
        for m in msgs:
            calls = m.get("tool_calls") if isinstance(m, dict) and m.get("role") == "assistant" else None
            if isinstance(calls, list):
                new = [self._emitted(c) for c in calls]
                if any(a is not b for a, b in zip(new, calls)):
                    m, changed = {**m, "tool_calls": new}, True
            out.append(m)
        return {**body, "messages": out} if changed else body
