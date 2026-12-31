# SPDX-License-Identifier: MIT
"""ERNIE chat family (model_type ernie5_5_moe): the model's own renderer (ernie_encoding) + a streaming reply parser for its wire format.

Output format (what the template teaches the model):
    <ernie:think> reasoning </ernie:think> answer
    <ernie:think> reasoning </ernie:think> [answer] <ernie:tool_call>\\n<invoke name="f"><parameter name="k">v</parameter>...</invoke>\\n</ernie:tool_call> <|ernie:im_end|>
Thinking off = the generation prompt already ends with `<ernie:think></ernie:think>`; thinking on = it ends with `<ernie:think>` (default, as the template).
Parameter values have no type tag: they are resolved against the tool's JSON schema (ernie_decoding), so "90" becomes 90 for an integer parameter.
The parser never raises. A malformed call goes out as content (its raw text) and is listed in `parser.errors`; `truncated` / `ended` are set as events.py asks.
Tool calls are emitted whole when their `</ernie:tool_call>` arrives (the arguments cannot be typed before); reasoning and content stream token by token."""
from __future__ import annotations

import json

from .base import ChatError, Rendered, partial_suffix, render_cut_texts
from . import ernie_decoding as dec
from . import ernie_encoding as enc
from kyojin_core.chat.family_base import FamilyBase
from kyojin_core.chat.events import ParserBase
from .reasoning import reasoning_options

THINK_TAGS = (enc.THINK, enc.THINK_END)
EFFORTS = enc.REASONING_EFFORTS
_MARKERS = (enc.THINK, enc.THINK_END, enc.CALL, enc.CALL_END, enc.END, enc.MASK, enc.START)
_ZW = "\u200b"


def _defang(text: str) -> str:
    """User text is encoded as text by the server: a literal control marker in it would become a control token. Break the marker with a zero-width space."""
    for m in _MARKERS + (enc.OUTPUT, enc.OUTPUT_END):
        if m in text:
            text = text.replace(m, m[0] + _ZW + m[1:])
    return text


def _clean(content):
    if isinstance(content, str):
        return _defang(content)
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part = {**part, "text": _defang(part["text"])}
            out.append(part)
        return out
    return content


class ErnieParser(ParserBase):
    @property
    def think_mode(self):
        return self.mode

    def __init__(self, thinking_first: bool, tools=None, parse_tools: bool = True):
        self.tools = tools
        self.parse_tools = parse_tools and bool(tools)
        self.mode = "reasoning" if thinking_first else "content"
        self.buf = ""
        self.ws = ""                    # whitespace held back: dropped at a block edge, flushed when more text of the same block follows
        self.lead = True                # nothing emitted in the current block yet
        self.call = ""
        self.n_calls = 0
        self.emitted = False
        self.errors: list = []
        self.truncated = False
        self.ended = False

    # ---- text of reasoning / content blocks
    def _text(self, seg: str, out: list) -> None:
        if not seg:
            return
        if self.lead:
            seg = seg.lstrip()
            if not seg:
                return
            self.lead = False
        body = seg.rstrip()
        if not body:
            self.ws += seg
            return
        out.append((self.mode, self.ws + body))
        self.ws = seg[len(body):]
        self.emitted = True

    def _edge(self) -> None:
        self.ws, self.lead = "", True

    def _raw_call(self, text: str, out: list) -> None:
        out.append(("content", text))
        self.emitted = True

    def _finish_call(self, body: str, out: list) -> None:
        try:
            try:
                calls = dec._parse_calls(body, self.tools, "schema")
            except dec.AmbiguousArgumentsError as e:                 # untyped value no schema can settle: keep the strings, say so
                self.errors.append(f"warning: {e}")
                calls = dec._parse_calls(body, self.tools, "raw")
        except (dec.CompletionParseError, ValueError, TypeError, KeyError) as e:
            self.errors.append(f"tool call: {e}")
            self._raw_call(enc.CALL + body + enc.CALL_END, out)
            return
        for c in calls:
            i = self.n_calls
            self.n_calls += 1
            f = c["function"]
            out += [("tool_start", i, c["id"], f["name"], None), ("tool_args", i, f["arguments"]), ("tool_end", i)]

    # ---- driver
    def feed(self, text: str, final: bool = False) -> list:
        out: list = []
        self.buf += text
        while True:
            if self.mode == "done":
                self.buf = ""
                return out
            hits = [(self.buf.find(m), m) for m in _MARKERS if m in self.buf]
            if not hits:
                if self.mode == "call":
                    keep = 0 if final else partial_suffix(self.buf, _MARKERS)
                    self.call += self.buf[:len(self.buf) - keep]
                    self.buf = self.buf[len(self.buf) - keep:]
                else:
                    keep = 0 if final else partial_suffix(self.buf, _MARKERS)
                    self._text(self.buf[:len(self.buf) - keep], out)
                    self.buf = self.buf[len(self.buf) - keep:]
                return out
            pos, m = min(hits)
            seg, self.buf = self.buf[:pos], self.buf[pos + len(m):]
            if self.mode == "call":
                self.call += seg
                if m == enc.CALL_END:
                    self._finish_call(self.call, out)
                    self.call, self.mode = "", "content"
                    self._edge()
                elif m == enc.END:
                    self.errors.append("tool call: reply ended before </ernie:tool_call>")
                    self.truncated = True
                    self._raw_call(enc.CALL + self.call, out)
                    self.call, self.mode, self.ended = "", "done", True
                else:
                    self.call += m                          # a stray marker inside the block: the parse reports it
                continue
            self._text(seg, out)
            if m == enc.THINK:
                if self.emitted:
                    self.errors.append("second <ernie:think> block dropped")
                else:
                    self.mode = "reasoning"
                    self._edge()
            elif m == enc.THINK_END:
                if self.mode != "reasoning":
                    self.errors.append("stray </ernie:think> dropped")
                self.mode = "content"
                self._edge()
            elif m == enc.CALL:
                if not self.parse_tools:
                    self._text(m, out)
                    continue
                if self.mode == "reasoning":
                    self.errors.append("tool call inside the think block (missing </ernie:think>)")
                self.mode = "call"
                self.call = ""
                self._edge()
            elif m in (enc.END, enc.MASK):
                self.ended = True
                self.mode = "done"
            elif m == enc.CALL_END and not self.parse_tools:
                self._text(m, out)
            elif m == enc.CALL_END:
                self.errors.append("stray </ernie:tool_call> dropped")
            # START: dropped

    def finish(self) -> list:
        out = self.feed("", final=True)
        if self.mode == "call":
            self.errors.append("tool call: reply cut before </ernie:tool_call>")
            self.truncated = True
            self._raw_call(enc.CALL + self.call + self.buf, out)
            self.call, self.buf, self.mode = "", "", "done"
        return out


class ErnieFamily(FamilyBase):
    name = "ernie55"
    think_tags = THINK_TAGS
    vision = None

    def __init__(self, tokenizer=None, model_dir: str = "", template: str | None = None, defaults: dict | None = None, **_):
        self.defaults = defaults or {}

    def template_kwargs(self, body: dict) -> dict:
        ctk = body.get("chat_template_kwargs") or {}
        if not isinstance(ctk, dict):
            raise ChatError("chat_template_kwargs must be an object")
        kw: dict = {}
        thinking, effort = reasoning_options(body, self.defaults)
        if thinking is not None:
            kw["enable_thinking"] = thinking
        if effort is not None:
            if effort not in EFFORTS:
                raise ChatError(f"reasoning_effort must be one of none, {', '.join(EFFORTS)}")
            kw["reasoning_effort"] = effort
        return kw

    def render(self, body: dict) -> Rendered:
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ChatError("messages must be a non-empty array")
        parse_tools = body.get("tool_choice") != "none"
        tools = body.get("tools") if parse_tools else None
        kw = self.template_kwargs(body)
        clean = []
        for m in msgs:
            if not isinstance(m, dict) or not isinstance(m.get("role"), str):
                raise ChatError("every message needs a role")
            m = {**m, "content": _clean(m.get("content"))} if "content" in m else dict(m)
            if m.get("content") is None:
                m["content"] = ""
            if m["role"] == "developer":                            # the newer name of the system role; the encoder knows the old one
                m["role"] = "system"
            clean.append(m)
        try:
            r = enc.render_chat(clean, tools=tools or None, add_generation_prompt=True, **kw)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise ChatError(f"cannot render this conversation: {e}") from e
        prompt = r.text
        cuts = render_cut_texts(lambda ms: enc.render_chat(ms, tools=tools or None, add_generation_prompt=False, **kw).text, clean, prompt)
        return Rendered(prompt, prompt.endswith(enc.THINK), parse_tools, tools, opts={"thinking": not prompt.endswith(enc.THINK_END)}, cut_texts=cuts)

    def parser(self, r: Rendered):
        return ErnieParser(r.thinking_first, r.tools, r.parse_tools)
