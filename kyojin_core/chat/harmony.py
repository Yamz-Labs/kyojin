"""Harmony (gpt-oss) channel parser + family."""
# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
import re
import uuid

from .base import Rendered, partial_suffix, resolve_tool_name
from .toolargs import repair_json

from .qwen import QwenFamily, _complete_calls
from kyojin_core.chat.events import ParserBase

H_CHANNELS = {"analysis": "reasoning", "final": "content", "commentary": "content"}
CHANNEL, MESSAGE = "<|channel|>", "<|message|>"
H_ENDS = ("<|end|>", "<|start|>assistant", "<|return|>", "<|call|>")
_TO = re.compile(r"\bto=(?:functions\.)?([\w.-]+)")


class HarmonyParser(ParserBase):
    """gpt-oss harmony output: a message is `header<|message|>body` up to a turn marker. The analysis channel streams as reasoning, the final and
    commentary ones as content; a message whose header names one of the request's tools (`to=functions.NAME`, before or after the channel) is held and
    becomes a tool call. The markers are dropped; one split over two pieces is held until it completes."""

    def __init__(self, tools: list | None = None, parse_tools: bool = True):
        self.mode, self.buf, self.lead = "content", "", True
        self.names = {(t.get("function") or t).get("name") for t in tools or []} if parse_tools else set()
        self.head = False                                     # inside a header, up to <|message|>
        self.fresh = True                                     # nothing read of this message yet: ` to=NAME<|channel|>..` is a header too
        self.next = False                                     # a turn marker was read: this is not the reply's first message
        self.call, self.held, self.n = None, "", 0            # the tool the message is for, its arguments so far, calls sent

    def _emit(self, seg: str, out: list) -> None:
        if self.call is not None:
            self.held += seg
            return
        if self.lead:
            seg = seg.lstrip()
            self.lead = not seg
        if seg and not (self.hide_reasoning and self.mode == "reasoning"):
            out.append((self.mode, seg))

    def _close(self, out: list, whole: bool) -> None:
        """the end of a message: its call, or its text when the arguments are no JSON object"""
        name, text = self.call, self.held
        self.call, self.held = None, ""
        if name is None:
            return
        try:
            ok, args = True, json.loads(text or "{}" if whole else text)
        except ValueError:
            ok, args = repair_json(text) if whole else (False, None)      # cut off: never a call with other arguments
        if ok and isinstance(args, dict):
            out += _complete_calls(self.n, [{"id": f"call_{uuid.uuid4().hex[:24]}", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}])
            self.n += 1
        else:
            self._emit(text, out)

    def _open(self, header: str) -> None:
        to, channel = _TO.search(header), re.search(r"<\|channel\|>\s*(\w+)", header)
        name = resolve_tool_name(to.group(1), self.names) if to else None
        self.call = name if name in self.names else None
        self.mode, self.lead = H_CHANNELS.get(channel.group(1) if channel else "", "content"), True

    def feed(self, text: str, final: bool = False) -> list:
        out: list = []
        self.buf += text
        while True:
            if self.fresh and not self.head:
                t = self.buf.lstrip()
                if final and self.next and "to=".startswith(t):       # cut in the header of a next message
                    self.buf = ""
                    return out
                if t.startswith("to=") or (not final and "to=".startswith(t)):
                    if not t.startswith("to="):
                        return out
                    self.head = True
            if self.head:
                pos = self.buf.find(MESSAGE)
                if pos < 0:
                    if final:
                        self.buf = ""                         # a header with no message: nothing was said
                    return out
                self._open(self.buf[:pos])
                self.buf, self.head, self.fresh = self.buf[pos + len(MESSAGE):], False, False
                continue
            tags = (CHANNEL,) + H_ENDS
            hits = [(self.buf.find(t), t) for t in tags if t in self.buf]
            if not hits:
                keep = 0 if final else partial_suffix(self.buf, tags)
                seg, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
                self.fresh = self.fresh and not seg
                self._emit(seg, out)
                return out
            pos, tag = min(hits)
            seg = self.buf[:pos]
            self._emit(seg.rstrip() if self.call is None and tag in (CHANNEL, "<|end|>") else seg, out)
            if tag == CHANNEL:
                self.buf, self.head = self.buf[pos:], True
            else:
                self.buf, self.fresh = self.buf[pos + len(tag):], True
                self._close(out, whole=tag == "<|call|>")
                self.mode, self.lead, self.next = "content", True, True

    def finish(self) -> list:
        out = self.feed("", final=True)
        self._close(out, whole=False)
        return out


class HarmonyFamily(QwenFamily):
    """QwenFamily rendering (the pack's own jinja template) with the harmony output parser."""
    name = "harmony"
    think_tags = (CHANNEL + "analysis" + MESSAGE, "<|end|>")      # a hidden block is not counted against max_tokens
    resume_close = "<|end|><|start|>assistant" + CHANNEL + "final" + MESSAGE

    def call_marks(self, tools: list) -> tuple:
        return ()                                  # its call format has no single opener to block: tool_choice none leaves the tools out

    def parser(self, r: Rendered):
        p = HarmonyParser(r.tools, r.parse_tools)
        p.hide_reasoning = bool((r.opts or {}).get("hide_reasoning"))
        return p
