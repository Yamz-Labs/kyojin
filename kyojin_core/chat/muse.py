# SPDX-License-Identifier: MIT
"""Muse chat family: the pack's own chat_template.jinja (recipient-block format `<|start|>ROLE to=RECIPIENT<|message|>TEXT<|eot|>`)
with a stream parser for its reply format.

Prompt: rendered by the model's Jinja template with `bos_token` / `eos_token` taken from tokenizer_config.json (the template starts with
`{{ bos_token }}`), `reasoning_effort` in low / medium / high / xhigh (server default medium comes from chat_defaults' auto probe) and
`add_generation_prompt` ending at `<|start|>assistant`. A tool call is a message `to=NAME` holding `<atem:function_calls><atem:invoke name="NAME">
<atem:parameter name="K">V</atem:parameter></atem:invoke></atem:function_calls>`: a call of one of the request's tools leaves as tool events, anything
else stays content.

Reply: the model continues the open assistant header with ` to=RECIPIENT<|message|>BODY`; `to=self` is private reasoning
(`reasoning_content`), `to=user` / `to=commentary` is answer content (`content`). `<|eom|>` closes a message and the model starts
another `<|start|>assistant...` message of the same turn; `<|eot|>` (id 200008, the turn stop) closes the turn. Markers are dropped and
any split marker waits for the rest of it, so the events do not depend on the stream chunking."""
from __future__ import annotations

import html
import json
import os
import re
from typing import Any

from .base import Rendered, answer_shape, partial_suffix
from .argstream import XmlCalls, XmlFormat
from .toolargs import param_schemas
from .qwen import QwenFamily
from kyojin_core.chat.events import ParserBase

START, MSG, EOM, EOT, EOS, BOS = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>", "<|begin_of_text|>"
TAGS = (START, MSG, EOM, EOT, EOS, BOS)
EOM_NEXT = (START, EOT, EOS)
END_NEXT = (EOT, EOS)
_RECIPIENT = re.compile(r"\bto=([A-Za-z0-9_.\-]+)")
OPEN, CLOSE = "<atem:function_calls>", "</atem:function_calls>"
CALLS = XmlFormat(re.compile(r'<atem:invoke name="([^"]*)">'), re.compile(r'<atem:parameter name="([^"]*)">'),
                  "</atem:parameter>", "</atem:invoke>", CLOSE, unescape=html.unescape,
                  param_head='<atem:parameter name="', invoke_head='<atem:invoke name="')


def _schemas(tools: list | None) -> dict:
    """{callable name: parameter schemas}; a namespace tool's functions answer to `namespace.name` and to `name`"""
    out: dict = {}
    for t in tools or []:
        members = [(f"{t.get('name')}.", m) for m in t.get("tools") or []] if t.get("type") == "namespace" else [("", t)]
        for ns, m in members:
            fn = m.get("function", m)
            out[f"{ns}{fn.get('name')}"] = out[fn.get("name")] = param_schemas(fn.get("parameters"))
    return out


class MuseParser(ParserBase):
    """feed(text) / finish() -> events ("reasoning", t) | ("content", t) | tool_start / tool_args / tool_end. The text is the tokenizer decode
    with special tokens kept."""

    def __init__(self, ignore_eos: bool = False, tools: list | None = None, parse_tools: bool = True):
        self.schemas = _schemas(tools) if parse_tools else {}
        self.tail, self.call, self.ncalls, self.truncated = "", None, 0, False     # held content, the open call block
        self.buf, self.early = "", []          # early: events of a call head the prompt holds, sent with the first reply text
        self.state = "hdr"                      # hdr: reading `assistant to=X` until <|message|>; block: emitting body text
        self.hdr = "assistant"                  # the prompt ended at `<|start|>assistant`
        self.mode = "content"
        self.ignore_eos = bool(ignore_eos)

    def _raw(self, seg: str, out: list) -> None:
        if not seg:
            return
        if self.state == "hdr":
            self.hdr += seg
        elif self.mode == "content" and self.schemas:
            self._content(seg, out)
        elif self.mode == "content" or (self.mode == "reasoning" and not self.hide_reasoning):
            out.append((self.mode, seg))

    def _say(self, text: str, out: list) -> None:
        if text and (text.strip() or not (self.ncalls or (self.call is not None and self.call.calls))):
            out.append(("content", text))

    def _content(self, seg: str, out: list) -> None:
        text, self.tail = self.tail + seg, ""
        while True:
            if self.call is None:
                i = text.find(OPEN)
                if i < 0:
                    keep = partial_suffix(text, (OPEN,))
                    self._say(text[:len(text) - keep], out)
                    self.tail = text[len(text) - keep:]
                    return
                self._say(text[:i], out)
                self.call, text = XmlCalls(CALLS, self.schemas, self.ncalls, strict=True), text[i + len(OPEN):]
            text = self.call.feed(text, out)
            if text is None:
                return
            call, self.call = self.call, None
            self.ncalls = call.index
            if not call.calls:
                self._say(OPEN + call.raw + CLOSE, out)

    def _end_message(self, out: list) -> None:
        """a message closed: give back what was held; an unclosed block keeps the calls it opened (`truncated` when one is unfinished), else it is content"""
        if self.call is not None:
            call, self.call = self.call, None
            call.finish(out)
            self.ncalls = call.index
            self.truncated = self.truncated or call.truncated
            if not call.calls:
                self._say(OPEN + call.raw, out)
        tail, self.tail = self.tail, ""
        self._say(tail, out)

    def _tag(self, tag: str) -> None:
        if tag == MSG:
            m = _RECIPIENT.search(self.hdr)
            self.mode = "reasoning" if (m and m.group(1) == "self") else "content"
            self.state = "block"
            self.hdr = ""
        elif tag in (EOM, EOT, EOS):
            if tag == EOS and self.ignore_eos:
                return
            self.state = "hdr"
            self.hdr = ""
            self.mode = "content"
        elif tag in (START, BOS):
            self.state = "hdr"
            self.hdr = ""
            self.mode = "content"

    def feed(self, text: str, final: bool = False) -> list:
        out, self.early = self.early, []
        self.buf += text
        while True:
            if self.call is not None and self.call.state == "value" and CALLS.value_end not in self.call.buf:
                buf, self.buf = self.buf, ""
                keep = 0 if final else partial_suffix(buf, (CALLS.value_end,))
                cut = buf.find(CALLS.value_end)
                n = cut + len(CALLS.value_end) if cut >= 0 else len(buf) - keep
                self._raw(buf[:n], out)
                self.buf = buf[n:]
                if cut < 0:
                    return out
                continue
            tags = TAGS if self.state == "hdr" else ((EOM, EOT) if self.ignore_eos else (EOM, EOT, EOS))
            hits = [(self.buf.find(t), t) for t in tags if t in self.buf]
            first_hit = min(hits)[0] if hits else None
            opened = self.buf.find(CALLS.param_head)
            if opened >= 0 and (first_hit is None or opened < first_hit):
                end = self.buf.find(">", opened)
                if end >= 0 and (first_hit is None or end < first_hit):
                    seg, self.buf = self.buf[:end + 1], self.buf[end + 1:]
                    self._raw(seg, out)
                    continue
                if end < 0 and not final:                   # opening parameter tag is split across deltas: hold it so a literal message tag in its value is not swallowed
                    self._raw(self.buf[:opened], out)
                    self.buf = self.buf[opened:]
                    return out
            if not hits:
                keep = 0 if final else partial_suffix(self.buf, tags + (CALLS.param_head,))
                seg = self.buf[:len(self.buf) - keep]
                self.buf = self.buf[len(self.buf) - keep:]
                self._raw(seg, out)
                return out
            pos, tag = min(hits)
            if self.state == "block":
                nxt = EOM_NEXT if tag == EOM else END_NEXT
                after = self.buf[pos + len(tag):]
                if not any(after.startswith(n) for n in nxt) and not (final and not after):
                    if not final and any(n.startswith(after) for n in nxt):
                        self._raw(self.buf[:pos], out)
                        self.buf = self.buf[pos:]
                        return out
                    self._raw(self.buf[:pos + len(tag)], out)
                    self.buf = after
                    continue
            seg = self.buf[:pos]
            self.buf = self.buf[pos + len(tag):]
            self._raw(seg, out)
            if tag != MSG:
                self._end_message(out)
            self._tag(tag)

    def finish(self) -> list:
        out = self.feed("", final=True)
        self._end_message(out)
        return out


class MuseFamily(QwenFamily):
    """Chat family `muse`: Jinja render with the template's bos_token / eos_token, recipient-block stream parser."""
    name = "muse"
    think_tags = ("to=self" + MSG, EOM)                  # the private block; a hidden one is not counted against max_tokens
    resume_close = EOM + START + "assistant to=user" + MSG          # a forced-shut block: the model cannot be left to write the answer's header

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        super().__init__(tokenizer, model_dir, template, defaults)
        self.bos = self.eos = ""
        try:
            with open(os.path.join(model_dir or "", "tokenizer_config.json")) as f:
                tc = json.load(f)
            self.bos = tc.get("bos_token") if isinstance(tc.get("bos_token"), str) else ""
            self.eos = tc.get("eos_token") if isinstance(tc.get("eos_token"), str) else ""
        except (OSError, ValueError):
            pass
        self.bos = self.bos or getattr(tokenizer, "bos_token", None) or ""
        self.eos = self.eos or getattr(tokenizer, "eos_token", None) or ""

    def template_kwargs(self, body: dict) -> dict:
        kw: dict[str, Any] = super().template_kwargs(body)
        if self.bos:
            kw["bos_token"] = self.bos
        if self.eos:
            kw["eos_token"] = self.eos
        return kw

    def answer(self, prompt: str, opens: tuple) -> tuple:
        """the answer is the message to the user: every header before it (private reasoning, a call to a tool) is free"""
        return answer_shape("to=user" + MSG, thinking=True)

    def call_marks(self, tools: list) -> tuple:
        """a call is a ` to=NAME` header or a call block in the text; the header is cut at the first letters no reply recipient starts with"""
        marks = [OPEN[:-1]]
        for name in _schemas(tools):
            k = next((k for k in range(1, len(name)) if not any(r.startswith(name[:k]) for r in ("self", "user", "commentary"))), len(name))
            marks.append(f" to={name[:k]}")
        return tuple(dict.fromkeys(marks))

    def forced_start(self, name: str | None) -> str:
        """a forced call opens this family's own call block"""
        head = f" to={name or 'commentary'}{MSG}{OPEN}\n<atem:invoke name=\""
        return head + (f'{name}">\n' if name else "")

    def parser(self, r: Rendered) -> Any:
        opts = r.opts or {}
        p = MuseParser(ignore_eos=bool(opts.get("ignore_eos")), tools=r.tools, parse_tools=r.parse_tools)
        p.hide_reasoning = bool(opts.get("hide_reasoning"))
        p.early = p.feed(opts.get("start") or "")    # a forced call: the prompt already opened it
        return p
