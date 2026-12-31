"""Qwen-style families: the <tool_call> stream Splitter, the Qwen / Jinja / Generic chat families (pack template + tag parser), format parsers (Mistral, Llama, Gemma)."""
# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from . import forced_call, learned_calls
from .base import ChatError, ConversationDates, Rendered, _compiled, _json_value, _text, jinja_cut_texts, pack_template, partial_suffix, render_jinja, resolve_tool_name, split_images, QUOTES, tag_shape
from .toolargs import coerce as _coerce
from .argstream import JsonBlock, XmlCalls, XmlFormat, tool_schemas
from .reasoning import reasoning_options
from kyojin_core.chat.family_base import FamilyBase
from kyojin_core.chat.events import ParserBase, split_events

def _complete_calls(index0: int, calls: list) -> list:
    """OpenAI tool-call dicts -> stream events."""
    ev = []
    for n, c in enumerate(calls, index0):
        ev.append(("tool_start", n, c["id"], c["function"]["name"], None))
        ev.append(("tool_args", n, c["function"]["arguments"]))
        ev.append(("tool_end", n))
    return ev


# ------------------------------------------------------------------------------------------------ qwen
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
CHANNEL_OPEN, CHANNEL_CLOSE = "<|channel>thought\n", "<channel|>"             # Gemma 4's thinking block
_CALLS = XmlFormat(re.compile(r"<function=([^>\s]+)\s*>"), re.compile(r"<parameter=([^>\s]+)\s*>"), "</parameter>", "</function>", TOOL_CLOSE,
                   trim_newline=True, param_head="<parameter=", invoke_head="<function=", block_open=TOOL_OPEN)
_CALL_HEAD = re.compile(r"<function=[^>\s]+\s*>")
_CALL_HEAD_OPEN = re.compile(r"<function=[^>\s]*\s*")


def starts_with(text: str, marks: tuple) -> bool | None:
    """True: `text` starts with one of `marks`; None: it may still become one; False: it cannot"""
    if text.startswith(marks):
        return True
    return None if any(m.startswith(text) for m in marks) else False


def qwen_call_head(rest: str) -> bool | None:
    """Does the text after <tool_call> open a call (`<function=NAME>` or a JSON object)? None: not known yet."""
    s = rest.lstrip()
    if s.startswith("{") or _CALL_HEAD.match(s):
        return True
    return None if "<function=".startswith(s) or _CALL_HEAD_OPEN.fullmatch(s) else False


EFFORT_ALIASES = {"high": "xhigh", "minimal": "low"}            # only for a level the template does not name itself (template_effort)
_LEVEL_RE = re.compile(r"""['"](none|no_think|minimal|low|medium|high|xhigh|max)['"]""")


class Splitter:
    """Incremental split of Qwen text into reasoning, content and tool-call text (tools/qwen/serve.py).

    `reasoning_first`: the generation prompt ended inside a <think> block, so the text starts as reasoning until </think>.
    From <tool_call> to </tool_call> everything is held for parse_tool_calls(); text after the close is content again.
    A reply may only name the tag: with `heads`, a tag not followed by the start of a call is plain text and the stream goes on; with `accept`,
    a closed block that holds no call goes back out as text of the block it was written in.
    Whitespace at the edges of a piece (the newlines around </think> and <tool_call>) is dropped."""

    def __init__(self, reasoning_first: bool, think_open: bool = False, think_tags: tuple = (THINK_OPEN, THINK_CLOSE), tool_tags: dict | None = None):
        self.think_open = think_open                       # the model itself opens the <think> block (SmolLM3 /think, Gemma 4 channel; no <think> in the generation prompt)
        self.opens = {think_tags[0]: think_tags[1]}        # think open tag -> its close tag (Hy4: the suffixed tags)
        if tuple(think_tags) == (THINK_OPEN, THINK_CLOSE):
            self.opens[CHANNEL_OPEN] = CHANNEL_CLOSE
        self.tool_tags = dict(tool_tags or {TOOL_OPEN: TOOL_CLOSE})    # tool block open tag -> its close tag
        self.tool_close = TOOL_CLOSE
        self.closers = [think_tags[1]]
        self.mode = "reasoning" if reasoning_first else "content"
        self.buf = ""
        self.ws = ""
        self.lead = reasoning_first
        self.tool_text = ""
        self.tool_from = 0
        self.said = self.after_call = False
        self.last = ""                                     # the last reasoning character read (a close tag after a quote may be quoted)
        self.calls = True                                  # False: <tool_call> is plain text (tool_choice none)
        self.calls_in_reasoning = True                     # False: a <tool_call> inside a think block is reasoning text (GLM)
        self.heads: dict = {}                              # tool open tag -> head(text after it): True a call, False plain text, None not known yet
        self.accept = None                                 # accept(block) -> False: this closed block holds no call
        self.block_end = None                              # block_end(out) -> end index in tool_text when the reader closes the block, else -1
        self.block_start = 0                               # where the open block begins in tool_text
        self.before = ("content", "", False)               # (mode, held whitespace, after_call) when that block opened
        self.refused = 0                                   # closed blocks given back as text
        self.cut_head = False                              # the reply ended inside what may have been the start of a call

    def start_tool(self, prefix: str) -> None:
        """The prompt already opened the tool wrapper (`<tool_calls…><tool_call…>` and maybe the name): everything the model writes is held call text."""
        self.mode = "tool"
        self.block_start, self.before = 0, ("content", "", False)
        self.tool_text = prefix
        self.tool_from = len(prefix)
        self.lead = False

    def _emit(self, seg: str, out: list) -> None:
        seg = self.ws + seg
        self.ws = ""
        if self.lead:
            seg = seg.lstrip()
            self.lead = not seg
        body = seg.rstrip()
        self.ws = seg[len(body):]
        if body:
            if self.mode == "content":
                if self.after_call and self.said:
                    body = "\n" + body
                self.said, self.after_call = True, False
            out.append((self.mode, body))

    def give_back(self, block: str, out: list) -> None:
        """the open block was no call: `block` leaves as text of the mode it was written in, with the whitespace that preceded it"""
        self.mode, self.ws, self.after_call = self.before
        self.lead = False
        self._emit(block, out)

    def feed(self, text: str, final: bool = False) -> list:
        out: list = []
        self.buf += text
        while True:
            if self.mode == "tool":
                self.tool_text += self.buf
                self.buf = ""
                if self.block_end is not None:
                    end = self.block_end(out)
                    if end < 0:
                        return out
                else:
                    end = self.tool_text.find(self.tool_close, self.tool_from)
                    if end < 0:
                        return out
                    end += len(self.tool_close)
                self.buf, self.tool_text = self.tool_text[end:], self.tool_text[:end]
                block = self.tool_text[self.block_start:]
                if self.accept is not None and not self.accept(block):
                    self.tool_text = self.tool_text[:self.block_start]
                    self.refused += 1
                    self.give_back(block, out)
                    continue
                self.mode, self.lead, self.after_call = "content", True, True
                continue
            opens = self.think_open and self.mode == "content" and not self.said and not self.tool_text    # only as the very first thing the model says
            tags = (list(self.tool_tags) if self.calls and (self.calls_in_reasoning or self.mode != "reasoning") else []) \
                + (self.closers if self.mode == "reasoning" else []) + (list(self.opens) if opens else [])
            hits = [(self.buf.find(t), t) for t in tags if t in self.buf and (t not in self.opens or not self.buf[:self.buf.find(t)].strip())]
            if hits:
                pos, tag = min(hits)
                if self.mode == "reasoning" and tag in self.closers:
                    q, end = self.buf[pos - 1] if pos else self.last, pos + len(tag)
                    if q and q in QUOTES:
                        if end == len(self.buf) and not final:             # the next character tells
                            self._emit(self.buf[:pos], out)
                            self.last, self.buf = q, self.buf[pos:]
                            return out
                        if self.buf[end:end + 1] == q:                     # "</think>": quoted text, still thinking
                            self._emit(self.buf[:end], out)
                            self.last, self.buf = tag[-1], self.buf[end:]
                            continue
                if tag in self.tool_tags and tag in self.heads:
                    rest = self.buf[pos + len(tag):]
                    verdict = self.heads[tag](rest)
                    if verdict is None and not final:                      # the next characters tell
                        self._emit(self.buf[:pos], out)
                        self.buf = self.buf[pos:]
                        return out
                    if not verdict:                                        # the reply names the tag
                        self.cut_head = self.cut_head or verdict is None
                        self._emit(self.buf[:pos + len(tag)], out)
                        self.buf = rest
                        continue
                self._emit(self.buf[:pos], out)
                before = (self.mode, self.ws, self.after_call)
                self.ws = ""
                self.buf = self.buf[pos + len(tag):]
                if tag in self.tool_tags:
                    self.before, self.block_start = before, len(self.tool_text)
                    self.tool_text += tag
                    self.mode, self.tool_from, self.tool_close = "tool", len(self.tool_text), self.tool_tags[tag]
                elif tag in self.opens:
                    self.mode, self.lead, self.think_open = "reasoning", True, False
                    self.closers = [self.opens[tag]]
                else:
                    self.mode, self.lead = "content", True
                continue
            keep = 0 if final else partial_suffix(self.buf, tags)
            self._emit(self.buf[:len(self.buf) - keep], out)
            if self.mode == "reasoning" and len(self.buf) > keep:
                self.last = self.buf[len(self.buf) - keep - 1]
            self.buf = self.buf[len(self.buf) - keep:]
            return out

    def finish(self) -> list:
        out = self.feed("", final=True)
        self.ws = ""
        return out


def parse_tool_calls(tool_text: str, tools: list | None) -> list:
    """Closed Qwen tool calls (<tool_call><function=NAME>...</tool_call> or <tool_call>{...}</tool_call>) to OpenAI tool_calls."""
    schemas = tool_schemas(tools)
    ev: list = []
    text, index = tool_text, 0
    while (i := text.find(TOOL_OPEN)) >= 0:
        body = text[i + len(TOOL_OPEN):]
        r = JsonBlock(TOOL_CLOSE, schemas, index) if body.lstrip().startswith("{") else XmlCalls(_CALLS, schemas, index)
        block_ev: list = []
        rest = r.feed(body, block_ev)
        if rest is None:
            break
        ev.extend(block_ev)
        index, text = r.index, rest
    return split_events(ev)["tool_calls"]


class QwenParser(ParserBase):
    """Reply parser backed by Splitter + the shared call reader (argstream.XmlCalls / JsonBlock) driven by a per-family format table."""

    @property
    def think_mode(self):
        return self.sp.mode

    def __init__(self, reasoning_first: bool, tools: list | None, parse_tools: bool = True, think_open: bool = False,
                 rows: dict | None = None, sp: Splitter | None = None):
        self.sp = sp if sp is not None else Splitter(reasoning_first, think_open)
        self.tools, self.parse_tools = tools, parse_tools
        self.rows = rows if rows is not None else {TOOL_OPEN: _CALLS}
        self.schemas = tool_schemas(tools)
        self.call, self.fed, self.ncalls, self._last_calls, self.truncated = None, 0, 0, 0, False
        self.sp.calls = parse_tools
        if sp is None:
            self.sp.heads = {TOOL_OPEN: qwen_call_head}
        self.sp.block_end = self._block_end
        self.sp.accept = lambda _block: self._last_calls > 0

    def _block_end(self, out: list) -> int:
        if self.call is None:
            block = self.sp.tool_text[self.sp.block_start:]
            tag = next(t for t in self.sp.tool_tags if block.startswith(t))
            fmt = self.rows[tag]
            body = block[len(tag):].lstrip()
            if fmt is _CALLS and not body:
                return -1
            if fmt is _CALLS and body.startswith("{"):
                self.call = JsonBlock(self.sp.tool_tags[tag], self.schemas, self.ncalls)
            else:
                self.call = XmlCalls(fmt, self.schemas, self.ncalls)
            self.fed = self.sp.block_start + (0 if fmt.feed_open else len(tag))
        rest = self.call.feed(self.sp.tool_text[self.fed:], out)
        self.fed = len(self.sp.tool_text)
        if rest is None:
            return -1
        r, self.call = self.call, None
        self.ncalls, self._last_calls = r.index, r.calls
        return len(self.sp.tool_text) - len(rest)

    def cut_block(self, raw: str, out: list) -> None:
        """the reply ended inside a block that holds no call: the text is given back as it was written and the reply counts as cut"""
        self.truncated = self.cut_as_text = True
        self.sp.give_back(raw, out)

    def _events(self, segments: list) -> list:
        return [e for e in segments if not (self.hide_reasoning and e[0] == "reasoning")]

    def feed(self, text: str) -> list:
        return self._events(self.sp.feed(text))

    def finish(self) -> list:
        ev = self._events(self.sp.finish())
        if not self.parse_tools:
            return ev
        cut = ""                                                 # a block the reply was cut in that opened no call
        r, self.call = self.call, None
        if r is not None:
            r.finish(ev)
            self.truncated = r.truncated
            self.ncalls = r.index
            if r.calls and not isinstance(r, JsonBlock) and r.state == "between" and r.fmt.invoke_head and r.buf.lstrip().startswith(r.fmt.invoke_head):
                cut = r.buf.lstrip()                             # a next call that never got its name: text
            if not r.calls:
                tag = next(t for t in self.sp.tool_tags if self.sp.tool_text[self.sp.block_start:].startswith(t))
                cut = self.sp.tool_text[self.sp.block_start:] if isinstance(r, JsonBlock) or r.fmt.feed_open else tag + r.raw
        elif self.sp.mode == "tool":
            cut = self.sp.tool_text[self.sp.block_start:]
        if cut:
            self.cut_block(cut, ev)
        self.truncated = self.truncated or self.sp.cut_head
        return ev


# Tool-call text of families with no row of their own: Mistral / Ministral "[TOOL_CALLS]name[ARGS]{json}" (or a JSON array), Llama 3.x "<|python_tag|>{json}" or a bare
# JSON object, Gemma 4 "<|tool_call>call:name{key:<|"|>text<|"|>}<tool_call|>". The text is held back from the first marker on and read once at the end; text that is not a call of
# one of the request's tools goes out as content, unchanged.
_CALL_MARKERS = ("[TOOL_CALLS]", "<|python_tag|>", "<|tool_call>")


def _json_calls(text: str, names: set) -> list:
    """{"name"|"function": ..., "arguments"|"parameters": ...} objects (one, several separated by ';' or newlines, or a JSON array) -> [(name, args)]."""
    dec, i, out = json.JSONDecoder(), 0, []
    text = text.strip()
    while i < len(text):
        if text[i] in "; \n\t":
            i += 1
            continue
        try:
            obj, i = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            return []
        for o in obj if isinstance(obj, list) else [obj]:
            if not isinstance(o, dict):
                return []
            fn = o.get("function")
            name = o.get("name") or (fn if isinstance(fn, str) else (fn or {}).get("name") if isinstance(fn, dict) else None)
            args = o.get("arguments", o.get("parameters", (fn or {}).get("arguments", {}) if isinstance(fn, dict) else {}))
            name = resolve_tool_name(name, names)
            if name not in names:
                return []
            out.append((name, args))
    return out


def _gemma_value(text: str):
    """Gemma 4 call arguments `{k:<|"|>text<|"|>,n:3,flag:true,l:[1,2]}` -> python value (JSON once keys and strings are quoted)."""
    strs: list = []

    def keep(m):
        strs.append(m.group(1))
        return f"\x00{len(strs) - 1}\x00"
    t = re.sub(r'<\|"\|>(.*?)<\|"\|>', keep, text, flags=re.S)
    t = re.sub(r'([{,]\s*)([A-Za-z_][\w.-]*)\s*:', r'\1"\2":', t)
    t = re.sub(r"\x00(\d+)\x00", lambda m: json.dumps(strs[int(m.group(1))], ensure_ascii=False), t)
    return json.loads(t)


def parse_format_calls(held: str, names: set) -> list:
    """The held text (from the first marker or bare '{') to [(name, args)]; [] when it is not a call of one of the tools."""
    calls: list = []
    if held.startswith("[TOOL_CALLS]"):
        for part in held.split("[TOOL_CALLS]")[1:]:
            part = part.strip()
            if "[ARGS]" in part:
                name, _, a = part.partition("[ARGS]")
                try:
                    args = json.loads(a.strip())
                except json.JSONDecodeError:
                    return []
                name = resolve_tool_name(name.strip(), names)
                if name not in names:
                    return []
                calls.append((name, args))
            else:
                got = _json_calls(part, names)
                if not got:
                    return []
                calls += got
    elif held.startswith("<|tool_call>"):
        for part in held.split("<|tool_call>")[1:]:
            m = re.match(r"\s*call:([^\s{]+)\s*(\{.*\})\s*(?:<tool_call\|>)?\s*$", part, re.S)
            name = resolve_tool_name(m.group(1), names) if m else None
            if name not in names:
                return []
            try:
                calls.append((name, _gemma_value(m.group(2))))
            except (json.JSONDecodeError, ValueError):
                return []
    else:
        body = held[len("<|python_tag|>"):] if held.startswith("<|python_tag|>") else held
        calls = _json_calls(body, names)
    return calls


class FormatQwenParser(QwenParser):
    """QwenParser plus the call formats above and the one learned from the pack's template (`fmt`, learned_calls.CallFormat), for the fallback (no row) chat family."""

    def __init__(self, reasoning_first: bool, tools: list | None, parse_tools: bool = True, think_open: bool = False, fmt=None):
        super().__init__(reasoning_first, tools, parse_tools, think_open)
        self.fmt, self.markers = fmt, _CALL_MARKERS + ((fmt.marker,) if fmt is not None else ())
        if fmt is not None and fmt.marker == TOOL_OPEN:                      # the same tag around another spelling: read by fmt, not by the splitter
            self.sp.calls = False
        self.names = {t.get("function", t).get("name") for t in (tools or [])} if parse_tools else set()
        self.buf, self.held, self.said = "", None, False

    def _content(self, text: str, out: list) -> None:
        if self.held is not None:
            self.held += text
            return
        self.buf += text
        hits = [(self.buf.find(m), m) for m in self.markers if m in self.buf]
        if hits:
            pos = min(hits)[0]
            self._flush(self.buf[:pos], out)
            self.held, self.buf = self.buf[pos:], ""
        elif not self.said and self.buf.lstrip().startswith("{"):             # Llama 3.x answers a tool request with a bare JSON object
            self.held, self.buf = self.buf, ""
        else:
            keep = partial_suffix(self.buf, self.markers)
            self._flush(self.buf[:len(self.buf) - keep], out)
            self.buf = self.buf[len(self.buf) - keep:]

    def _flush(self, text: str, out: list) -> None:
        if text:
            out.append(("content", text))
            self.said = self.said or bool(text.strip())

    def feed(self, text: str) -> list:
        ev = super().feed(text)
        if not self.names:
            return ev
        out: list = []
        for e in ev:
            if e[0] == "content":
                self._content(e[1], out)
            else:
                out.append(e)
        return out

    def finish(self) -> list:
        ev = super().finish()
        if not self.names:
            return ev
        out: list = []
        for e in ev:
            if e[0] == "content":
                self._content(e[1], out)
            else:
                out.append(e)
        held, tail = self.held, self.buf
        self.held, self.buf = None, ""
        if held is not None:
            calls = (self.fmt.parse(held.strip(), self.tools) if self.fmt is not None else None) or parse_format_calls(held.strip(), self.names)
            if calls:
                n0 = self.ncalls
                out += _complete_calls(n0, [{"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                                              "function": {"name": n, "arguments": a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)}} for n, a in calls])
            else:
                self._flush(held, out)
        self._flush(tail, out)
        return out


def config_chat_template(model_dir: str) -> str | None:
    """tokenizer_config.json "chat_template": a string, or transformers' named list ([{"name", "template"}]: "default", else the first); None if absent"""
    p = Path(model_dir) / "tokenizer_config.json"
    if not p.is_file():
        return None
    try:
        ct = json.loads(p.read_text()).get("chat_template")
    except (ValueError, OSError, AttributeError):
        return None
    if isinstance(ct, list):
        named = {e.get("name"): e.get("template") for e in ct if isinstance(e, dict)}
        ct = named.get("default") or next((t for t in named.values() if t), None)
    return ct if isinstance(ct, str) and ct.strip() else None


class QwenFamily(FamilyBase):
    name = "qwen"
    force_calls = True                                                       # tool_choice required / named: the prompt ends in the call (chat/forced_call.py)

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        path = Path(model_dir) / "chat_template.jinja"
        self.template = template or pack_template((path.read_text() if path.is_file() else getattr(tokenizer, "chat_template", None)) or config_chat_template(model_dir))
        if not self.template:
            raise ChatError(f"no chat template in {model_dir}")
        self.defaults = defaults or {}
        self.vision = None                                                   # visiongen: the served model's GenVision (set by the server), else images are rejected
        self.dates = ConversationDates()

    def call_marks(self, tools: list) -> tuple:
        """what opens a tool call in this family's replies, blocked under tool_choice none; () = unknown format (the tools then leave the prompt)"""
        return ("<tool_call>",) if self.force_calls else ()

    def template_kwargs(self, body: dict) -> dict:
        kw: dict = {}
        ctk = body.get("chat_template_kwargs") or {}
        if not isinstance(ctk, dict):
            raise ChatError("chat_template_kwargs must be an object")
        thinking, effort = reasoning_options(body, self.defaults)
        if thinking is not None:
            kw["enable_thinking"] = thinking
        if effort is not None:
            kw["reasoning_effort"] = self.template_effort(effort) if isinstance(effort, str) else effort
        if self.off_by_effort(kw):                                           # no off switch: the shortest thought, which the parser hides
            kw["reasoning_effort"] = "low"
        rf = body.get("response_format")
        if rf is not None and "response_format" in (self.template or ""):    # a template that tells the model the schema (beside the token mask)
            kw["response_format"] = rf
        if ctk.get("effort_guidance"):                                       # V1 (v1.8.11+): the medium guidance text is opt-in, per request
            kw["effort_guidance"] = True
        return kw

    def template_levels(self) -> set:
        """the effort levels the template names as string literals; empty: it names none"""
        return set(_LEVEL_RE.findall(self.template or ""))

    def template_effort(self, effort: str) -> str:
        """the level handed to the template for a requested one. "high" becomes "xhigh" only when the template names xhigh and not high:
        a template that prints the level as is names neither and keeps it"""
        levels = self.template_levels()
        if effort in levels or (effort == "high" and "xhigh" not in levels):
            return effort
        return EFFORT_ALIASES.get(effort, effort)

    def off_by_effort(self, kw: dict) -> bool:
        """thinking is asked off and the template has `reasoning_effort` but no `enable_thinking` switch (nor an off level of its own)"""
        t, levels = self.template or "", self.template_levels()
        return (kw.get("enable_thinking") is False and "reasoning_effort" in t and "enable_thinking" not in t
                and not levels & {"none", "no_think"} and ("low" in levels or len(levels) < 2))    # one literal is a default, several a closed list

    def forced_start(self, name: str | None) -> str:
        """what a forced call appends to the prompt, in the family's own call format"""
        return forced_call.qwen_start(self.template, name)

    def render(self, body: dict) -> Rendered:
        with self.dates.frozen(body.get("messages")):
            return self._render(body)

    def _render(self, body: dict) -> Rendered:
        tools = body.get("tools")
        parse_tools = body.get("tool_choice") != "none"
        block = tuple(self.call_marks(tools)) if not parse_tools and tools else ()
        if not parse_tools and not block:
            tools = None
        tools, fname, force = forced_call.forced(tools, body.get("tool_choice")) if self.force_calls else (tools, None, False)
        kw = self.template_kwargs(body)
        if force and "enable_thinking" in self.template:                     # a forced call needs no thinking; a template with no switch keeps its effort (it sits in the system prompt)
            kw.pop("reasoning_effort", None)
            kw["enable_thinking"] = False
        msgs, images = body.get("messages"), []
        if self.vision is not None:
            msgs, images = split_images(msgs)
            if images:
                kw["parts"] = True
        prompt = render_jinja(self.template, msgs, tools, **kw)
        cuts = jinja_cut_texts(self.template, msgs, tools, prompt, **kw)
        opts = {"hide_reasoning": True} if self.off_by_effort(kw) else {}
        if force:
            if prompt.rstrip().endswith(THINK_OPEN):                         # a template that opens <think> whatever enable_thinking says: close it empty
                prompt += ("" if prompt.endswith("\n") else "\n") + "\n" + THINK_CLOSE + "\n\n"
            opts["start"] = self.forced_start(fname)
            prompt += opts["start"]
        answer = self.answer(prompt, tuple(self.call_marks(tools)) if parse_tools and tools else ())
        return Rendered(prompt, prompt.rstrip().endswith("<think>"), parse_tools, tools, opts, cut_texts=cuts, images=images, block=block, answer=answer)

    def answer(self, prompt: str, opens: tuple) -> tuple:
        """Rendered.answer of this family's reply"""
        return tag_shape(prompt, self.template, opens)

    def parser(self, r: Rendered):
        # think_open: a template that does not open <think> in the generation prompt (Qwen3 2504) leaves it to the model; its leading <think> is reasoning
        p = QwenParser(r.thinking_first, r.tools, r.parse_tools, think_open=True)
        p.hide_reasoning = bool((r.opts or {}).get("hide_reasoning"))
        if (r.opts or {}).get("start"):
            p.sp.start_tool(r.opts["start"])                                 # forced call: the prompt holds the call head
        return p


# ------------------------------------------------------------------------------------------------ harmony (gpt-oss)
class JinjaFamily(QwenFamily):
    """KYOJIN_CHAT_FALLBACK: a model_type with no modeldesc row. The pack's own chat template with the tokenizer's special tokens (bos_token, eos_token ...) as template
    variables, the way transformers' apply_chat_template passes them: the server encodes a rendered prompt without special tokens, so a template that prints
    {{ bos_token }} (Gemma, Llama, Mistral) must see it or the model never reads a BOS. Tool calls and <think> are parsed as the Qwen family does, else in the format the template itself writes (learned_calls)."""
    name = "jinja"
    force_calls = False                                                      # the pack's own template: its call format is not known

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        try:
            super().__init__(tokenizer, model_dir, template, defaults)
        except ChatError as e:                       # a base pack without a chat template still serves raw completions; chat requests get the error
            self.template, self.defaults, self.vision, self.no_template = None, defaults or {}, None, str(e)
        self.tokens = {k: v for k, v in (getattr(tokenizer, "special_tokens_map", None) or {}).items() if isinstance(v, str)}
        self._format = None                                                  # learned at the first request with tools

    def render(self, body: dict) -> Rendered:
        if self.template is None:
            raise ChatError(f"{self.no_template}: /v1/chat/completions needs one, /v1/completions works")
        return super().render(body)

    def template_kwargs(self, body: dict) -> dict:
        # none_tools: a request without tools renders `tools=None`, as transformers' apply_chat_template does (Llama 3.x tests `tools is not none` and would
        # otherwise put its tool-calling system prompt into every plain chat: the model then answers with a <|python_tag|>{"name": ...} call)
        return {**self.tokens, **super().template_kwargs(body), "none_tools": True}

    def call_format(self):
        """the learned tool-call format of the template; None when the parsers here read its calls already, or it shows none that can be learned"""
        if self._format is None:
            def render(body):
                return self.render(body).prompt

            def known(text, tools, fmt=None):
                p = FormatQwenParser(False, tools, True, think_open=True, fmt=fmt)
                ev = p.feed(text) + p.finish()
                args: dict = {}
                for e in ev:
                    if e[0] == "tool_args":                                  # streamed arguments leave in pieces
                        args[e[1]] = args.get(e[1], "") + e[2]
                return [(e[3], json.loads(args[e[1]])) for e in ev if e[0] == "tool_start"]
            fmt = None if learned_calls.reads_back(render, known) else learned_calls.learn(render)
            self._format = (fmt if fmt is not None and learned_calls.reads_back(render, lambda text, tools: known(text, tools, fmt)) else None,)
        return self._format[0]

    def parser(self, r: Rendered):
        p = FormatQwenParser(r.thinking_first, r.tools, r.parse_tools, think_open=True, fmt=self.call_format() if r.tools and r.parse_tools else None)
        p.hide_reasoning = bool((r.opts or {}).get("hide_reasoning"))
        return p


class GenericFamily(QwenFamily):
    """A bare GGUF of an architecture with no family of its own (llama, mistral3, gemma, glm4, glm4_moe, deepseek_v3 ...): the prompt is the file's own
    tokenizer.chat_template (tokenizer_config.json written from the metadata), stop ids come from the file (generation_config.json), nothing is assumed about the
    reply format: reasoning tags and tool calls are NOT parsed (the template still renders the tools it is given), the reply comes back as text."""
    name = "generic"

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        super().__init__(tokenizer, model_dir, template, defaults)
        self.tokens = {"bos_token": getattr(tokenizer, "bos_token", None) or "", "eos_token": getattr(tokenizer, "eos_token", None) or ""}   # llama-2 / gemma templates print them
        bos = getattr(tokenizer, "bos_token_id", None)
        try:                                                                                     # the tokenizer adds the BOS itself: a template that prints it too must not double it
            self.strip_bos = bool(self.tokens["bos_token"]) and bos is not None and bos in tokenizer.encode("", add_special_tokens=True)
        except Exception:                                                                        # noqa: BLE001
            self.strip_bos = False

    def render(self, body: dict) -> Rendered:
        tools = body.get("tools") if body.get("tool_choice") != "none" else None
        kw = {**self.tokens, **self.template_kwargs(body), "none_tools": True}       # the file's template is written for apply_chat_template
        msgs, images = body.get("messages"), []
        if self.vision is not None:                                                  # as QwenFamily: the file's template places each image
            msgs, images = split_images(msgs)
            if images:
                kw["parts"] = True
        with self.dates.frozen(msgs):
            prompt = render_jinja(self.template, msgs, tools, **kw)
            cuts = jinja_cut_texts(self.template, msgs, tools, prompt, **kw)
        b = self.tokens["bos_token"]
        if self.strip_bos and prompt.startswith(b):                                              # llama.cpp does the same (common_chat_templates_apply: add_bos + prompt starts with bos)
            prompt = prompt[len(b):]
            cuts = [c[len(b):] if c.startswith(b) else c for c in cuts]
        return Rendered(prompt, False, False, tools, cut_texts=cuts, images=images)


