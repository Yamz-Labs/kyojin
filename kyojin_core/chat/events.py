# SPDX-License-Identifier: MIT
"""The one parser interface of kyojin_core.chat.

A reply parser is built per request by `family.parser(rendered)` and has two methods:
    feed(text: str) -> list[Event]     text = the decoded reply chunk, special tokens kept
    finish() -> list[Event]            end of the reply: flush what was held back
Events are plain tuples, the same whatever the chunking of the text:
    ("reasoning", text)   ("content", text)
    ("tool_start", index, call_id, name, namespace_or_None)   ("tool_args", index, json_text)   ("tool_end", index)
Tool-call arguments are a JSON string (OpenAI shape). The parser never raises on model output: a malformed call goes out as content.
Optional attributes the server reads when present: `truncated` (a call was cut short), `ended` (the reply closed itself on EOS)."""
from __future__ import annotations

import json

from typing import Any, Protocol

Event = tuple


class ParserBase:
    """What the server reads off a reply parser besides feed / finish: think_mode is the parser's current block ("reasoning" inside a think block,
    "tool" / "call" while a call's text is held, another string outside) or None when the parser does not track one (loop guard / EOS-in-think watch
    are then off). By default it is the parser's `mode`: a parser that keeps its block there is watched without more code.
    hide_reasoning True: thinking was asked off but the model still writes a think block, which the parser consumes; the client's max_tokens then does
    not count it (server/stream.py HiddenThink)."""

    hide_reasoning: bool = False
    cut_as_text: bool = False      # `truncated` because of a block that opened no call: its text went out, there is no call to leave open

    @property
    def think_mode(self) -> str | None:
        return getattr(self, "mode", None)


class ReplyParser(Protocol):
    def feed(self, text: str) -> list[Event]: ...
    def finish(self) -> list[Event]: ...


def split_events(events: list[Event]) -> dict[str, Any]:
    """Events -> {"reasoning_content", "content", "tool_calls"} with OpenAI tool-call objects."""
    reasoning, content, calls = [], [], []
    for ev in events:
        if ev[0] == "reasoning":
            reasoning.append(ev[1])
        elif ev[0] == "content":
            content.append(ev[1])
        elif ev[0] == "tool_start":
            call = {"id": ev[2], "type": "function", "function": {"name": ev[3], "arguments": ""}}
            if ev[4] is not None:
                call["namespace"] = ev[4]
            calls.append(call)
        elif ev[0] == "tool_args":
            calls[ev[1]]["function"]["arguments"] += ev[2]
    return {"reasoning_content": "".join(reasoning), "content": "".join(content), "tool_calls": calls}


def parse_reply(family, rendered, text: str, chunk: int = 0) -> dict[str, Any]:
    """The whole reply through the family's parser (chunk > 0: fed `chunk` characters at a time, to exercise the streaming path)."""
    p = family.parser(rendered)
    ev: list = []
    if chunk > 0:
        for i in range(0, len(text), chunk):
            ev += p.feed(text[i:i + chunk])
    else:
        ev += p.feed(text)
    ev += p.finish()
    msg = split_events(ev)
    if hasattr(p, "truncated"):
        msg["truncated"] = bool(p.truncated)
    return msg


def _whole(args: str) -> bool:
    try:
        json.loads(args)
    except ValueError:
        return False
    return True


def call_left_open(parser) -> bool:
    """the reply was cut inside a tool call that was already started: that call must not be closed"""
    return bool(getattr(parser, "truncated", False)) and not getattr(parser, "cut_as_text", False)


def only_tags_missing(parser) -> bool:
    """Asked before finish(): the open call holds whole arguments, only its closing tags are not written. The model ended its turn there by itself:
    that call is complete. A value, a tag or a name left half written is not."""
    call = getattr(parser, "call", None)                              # argstream.XmlCalls of the Qwen, GLM, Hy4 and Muse parsers
    if call is not None:
        if hasattr(call, "only_tags_missing"):
            return call.only_tags_missing() and not getattr(parser, "buf", "").strip()
        return getattr(call, "state", "") == "invoke" and call.nargs > 0 and not call.buf.strip() and not getattr(parser, "buf", "").strip()
    mode = getattr(parser, "mode", "")                                # DeepSeek V4.1
    if mode == "param":
        return parser.buf.strip() == "</｜DSML｜ parameter>"
    return mode == "invoke" and getattr(parser, "_args_open", False) and not parser.buf.strip()


def leave_cut_call_open(last: list, args: list) -> list:
    """The events `finish()` gave for a reply cut inside a tool call (parser.truncated), without the ones that close the cut call's JSON: closed, half a
    path or half a file is a valid call and an agent runs it. `args` = the argument text each call had before finish(). The cut call is the one still
    open there, else the last one `last` starts."""
    i, said = len(args) - 1, args[-1] if args else ""
    if i < 0 or _whole(said):
        started = [ev[1] for ev in last if ev[0] == "tool_start"]
        if not started:
            return last
        i, said = started[-1], ""
    out = []
    for ev in last:
        if ev[0] == "tool_args" and ev[1] == i:
            if said:
                continue
            said, ev = "{", ("tool_args", i, "{")                  # nothing written yet: no text at all would read as a call without arguments
        out.append(ev)
    if not said and ("tool_end", i) in out:                         # closed with no argument event at all: same reading, same mark
        out.insert(out.index(("tool_end", i)), ("tool_args", i, "{"))
    return out
