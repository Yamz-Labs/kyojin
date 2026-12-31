"""GLM-5 and Hy4 families: <tool_call> + <arg_key>/<arg_value> tag format."""
# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import forced_call
from .argstream import XmlCalls, XmlFormat, tool_schemas
from .base import ChatError, Rendered, _json_value, jinja_cut_texts, render_jinja, split_images, tag_shape
from . import ds41_render as ds41_chat
from .events import split_events
from .reasoning import reasoning_options

ASSETS = Path(__file__).with_name("assets")

from .qwen import QwenParser, Splitter, starts_with
from kyojin_core.chat.family_base import FamilyBase

GLM_TAG_SUFFIX = ""                                                  # GLM-5: <tool_call> <arg_key> <arg_value> as they are; Hy4: every tag carries HY4_SUFFIX
_GLM_FMTS: dict = {}


def glm_format(suffix: str = GLM_TAG_SUFFIX, wrapper: bool = False) -> XmlFormat:
    """XmlFormat of GLM-shaped tool-call tags with `suffix` ("" = GLM-5, ":6124c78e" = Hy4)."""
    key = (suffix, wrapper)
    hit = _GLM_FMTS.get(key)
    if hit is None:
        e = re.escape
        hit = _GLM_FMTS[key] = XmlFormat(
            re.compile(e(f"<tool_call{suffix}>") + r"\s*([^\s<]+)(?=\s*<)"),
            re.compile(e(f"<arg_key{suffix}>") + r"\s*(.*?)\s*" + e(f"</arg_key{suffix}>") + r"\s*" + e(f"<arg_value{suffix}>"), re.S),
            f"</arg_value{suffix}>", f"</tool_call{suffix}>", f"</tool_calls{suffix}>" if wrapper else f"</tool_call{suffix}>",
            param_head=f"<arg_key{suffix}>", invoke_head=f"<tool_call{suffix}>", feed_open=not wrapper, single=not wrapper, untyped="json")
    return hit


def glm_call_head(suffix: str):
    """head(text after <tool_call>): NAME then <arg_key> or the close tag; None: not known yet, False: the reply only names the tag"""
    marks = (f"<arg_key{suffix}>", f"</tool_call{suffix}>")

    def head(rest: str) -> bool | None:
        m = re.match(r"\s*([^\s<]*)\s*", rest)
        tail = rest[m.end():]
        if not tail:
            return None
        return starts_with(tail, marks) if m.group(1) else False
    return head


def glm_parse_tool_calls(tool_text: str, tools: list | None = None, suffix: str = GLM_TAG_SUFFIX) -> list:
    """Closed GLM tool calls (<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>) to OpenAI tool_calls."""
    schemas = tool_schemas(tools)
    fmt = glm_format(suffix)
    open_tag = f"<tool_call{suffix}>"
    ev: list = []
    text, index = tool_text, 0
    while (i := text.find(open_tag)) >= 0:
        r = XmlCalls(fmt, schemas, index)
        rest = r.feed(text[i:], ev)
        if rest is None:
            break
        index, text = r.index, rest
    return split_events(ev)["tool_calls"]


def glm_parse_completion(text: str, tools: list | None = None, parser=None) -> dict:
    """A whole GLM completion (the text after the generation prompt's open <think>, or with its own <think> ...) -> OpenAI message fields.
    `parser`: another GLM-shaped stream parser (Hy4Parser), default GlmParser(False, True, tools)."""
    p = parser if parser is not None else GlmParser(False, True, tools)
    parsed = split_events(p.feed(text) + p.finish())
    message: dict = {"role": "assistant", "content": parsed["content"]}
    if parsed["reasoning_content"]:
        message["reasoning_content"] = parsed["reasoning_content"]
    if parsed["tool_calls"]:
        message["tool_calls"] = parsed["tool_calls"]
    return message


class GlmParser(QwenParser):
    """GLM-5 reply: reasoning up to </think> (reasoning_content), prose (content) and <tool_call>...</tool_call> blocks streamed through the shared
    call reader. `<tool_call>` inside a think block is reasoning text; with tool_choice "none" it is content."""

    suffix = GLM_TAG_SUFFIX

    def __init__(self, reasoning_first: bool, parse_tools: bool = True, tools: list | None = None):
        super().__init__(reasoning_first, tools, parse_tools, think_open=True, rows={f"<tool_call{self.suffix}>": glm_format(self.suffix)})
        self.sp.calls_in_reasoning = False
        self.sp.heads = {f"<tool_call{self.suffix}>": glm_call_head(self.suffix)}


def _glm_messages(messages):
    """OpenAI messages -> what the GLM template reads: `reasoning` (the OpenRouter spelling) read as reasoning_content, tool-call arguments as objects."""
    if not isinstance(messages, list):
        return messages
    out = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant":
            m = dict(m)
            if not isinstance(m.get("reasoning_content"), str) and isinstance(m.get("reasoning"), str):
                m["reasoning_content"] = m["reasoning"]
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    fn = dict(c.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        args = _json_value(args) if args.strip() else {}
                    if args is None:
                        args = {}
                    if not isinstance(args, dict):
                        raise ChatError("tool_calls: function.arguments must be a JSON object")
                    calls.append(dict(c, function=dict(fn, arguments=args)))
                m["tool_calls"] = calls
        out.append(m)
    return out


class GlmFamily(FamilyBase):
    name = "glm"
    DEFAULTS = {"reasoning_effort": "medium"}

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        self.template = template or (ASSETS / "glm53-template-medium.jinja").read_text()
        self.defaults = {**self.DEFAULTS, **(defaults or {})}
        self.vision = None                                         # vision.wire: the served pack's Vision (image parts -> the template's image placeholder)

    def _options(self, body: dict, ctk: dict) -> tuple[bool, Any]:
        """(thinking, reasoning effort) of a request via the shared reasoning reader (chat/reasoning.py).
        The GLM template knows low / high (anything else renders as max; medium is this server's own level)."""
        thinking, effort = reasoning_options(body, self.defaults)
        if thinking is None:
            thinking = True
        if not isinstance(effort, str) or effort == "none":
            effort = "medium"
        return thinking, {"minimal": "low"}.get(effort, effort)

    def render(self, body: dict) -> Rendered:
        tools = body.get("tools")
        parse_tools = body.get("tool_choice") != "none"
        block = ("<tool_call>",) if tools and not parse_tools else ()
        tools, fname, force = forced_call.forced(tools, body.get("tool_choice"))
        ctk = body.get("chat_template_kwargs") or {}
        if not isinstance(ctk, dict):
            raise ChatError("chat_template_kwargs must be an object")
        pick = lambda key, default=None: ctk[key] if ctk.get(key) is not None else body.get(key, default)   # noqa: E731
        thinking, effort = self._options(body, ctk)
        if force:                                                    # a forced call needs no thinking: the prompt ends in the call itself
            thinking = False
        kw = {"clear_thinking": pick("clear_thinking")}
        if effort is not None:
            kw["reasoning_effort"] = effort
        if pick("effort_guidance", False):   # opt-in medium guidance text (per request), off by default
            kw["effort_guidance"] = True
        messages, images = _glm_messages(body.get("messages")), []
        if self.vision is not None:                               # image parts -> {"type": "image"}: the template writes <|begin_of_image|><|image|><|end_of_image|>
            messages, images = split_images(messages)
            if images:
                kw["parts"] = True
        prompt = render_jinja(self.template, messages, tools, **kw)
        cuts = jinja_cut_texts(self.template, messages, tools, prompt, **kw)
        if not thinking and prompt.endswith("<think>"):          # the template always opens a think block: close it empty (how it renders earlier turns)
            prompt += "</think>"
        opts = {}
        if force:
            opts["start"] = forced_call.glm_start(fname)
            prompt += opts["start"]
        return Rendered(prompt, prompt.rstrip().endswith("<think>"), parse_tools, tools, opts, cut_texts=cuts, images=images, block=block,
                        answer=tag_shape(prompt, self.template, ("<tool_call>",) if tools and parse_tools else ()))

    def parser(self, r: Rendered):
        p = GlmParser(r.thinking_first, r.parse_tools, r.tools)
        if (r.opts or {}).get("start"):
            p.sp.start_tool(r.opts["start"])                         # forced call: the prompt holds the call head
        return p


# ------------------------------------------------------------------------------------------------ hy4 (Hy4-flash, GGUF hy_v4_flash)
HY4_SUFFIX = ":6124c78e"                                             # every control tag of the Hy4 template carries it; each tag is one token (Hy4.1: another suffix, hy4_suffix)
HY4_CALLS_OPEN, HY4_CALLS_CLOSE = f"<tool_calls{HY4_SUFFIX}>", f"</tool_calls{HY4_SUFFIX}>"    # 120035 / ..
HY4_CALL_OPEN, HY4_CALL_CLOSE = f"<tool_call{HY4_SUFFIX}>", f"</tool_call{HY4_SUFFIX}>"        # 120033 / ..
HY4_EFFORTS = ("no_think", "low", "high", "max")                     # what the template accepts (any other value raises in it)
HY4_EFFORT_ALIASES = {"none": "no_think", "minimal": "low", "medium": "high", "xhigh": "max"}   # OpenAI / Hermes spellings -> the template's


def hy4_suffix(template: str) -> str:
    """the suffix of the control tags, as this pack's template writes them (Hy4 :6124c78e, Hy4.1 :opensource)"""
    try:
        m = re.search(r"<think(:\w+)>", render_jinja(template, [{"role": "user", "content": "x"}], None))
    except Exception:                                                  # noqa: BLE001  a template that needs more than one plain turn
        m = None
    return m.group(1) if m else HY4_SUFFIX


def hy4_efforts(template: str) -> tuple:
    """the efforts of HY4_EFFORTS this pack's template renders (a template may accept a subset and raise on the rest)"""
    got = []
    for e in HY4_EFFORTS:
        try:
            render_jinja(template, [{"role": "user", "content": "x"}], None, reasoning_effort=e)
        except Exception:                                              # noqa: BLE001  the template refuses this level
            continue
        got.append(e)
    return tuple(got) or HY4_EFFORTS


class Hy4Parser(GlmParser):
    """Hy4-flash reply: GlmParser with the suffixed tags. Reasoning up to </think:6124c78e>, then content; the <tool_calls:6124c78e> ...
    </tool_calls:6124c78e> block (or a bare <tool_call:6124c78e> block when the model leaves the wrapper out) is streamed through the shared reader."""

    def __init__(self, reasoning_first: bool, parse_tools: bool = True, tools: list | None = None, start: str | None = None, suffix: str = HY4_SUFFIX):
        self.suffix = suffix
        sp = Splitter(reasoning_first, think_open=True, think_tags=(f"<think{suffix}>", f"</think{suffix}>"),
                      tool_tags={f"<{t}{suffix}>": f"</{t}{suffix}>" for t in ("tool_calls", "tool_call")})
        rows = {f"<tool_calls{suffix}>": glm_format(suffix, wrapper=True), f"<tool_call{suffix}>": glm_format(suffix)}
        QwenParser.__init__(self, reasoning_first, tools, parse_tools, rows=rows, sp=sp)
        self.sp.calls_in_reasoning = False
        call = f"<tool_call{suffix}>"
        self.sp.heads = {call: glm_call_head(suffix), f"<tool_calls{suffix}>": lambda rest: starts_with(rest.lstrip(), (call,))}
        if start:                                            # forced call: the prompt already holds the wrapper and the call head
            self.sp.start_tool(start)


def hy4_parse_completion(text: str, tools: list | None = None, reasoning_first: bool = True) -> dict:
    """A whole Hy4 completion (by default the text after the generation prompt's open <think:6124c78e>) -> OpenAI message fields."""
    return glm_parse_completion(text, tools, Hy4Parser(reasoning_first, True, tools))


class Hy4Family(FamilyBase):
    """Hy4-flash: the GGUF's own tokenizer.chat_template (tokenizer_config.json of the serve directory), rendered as transformers does.
    Reasoning: the template's `reasoning_effort` no_think / low / high / max (default: left to the template, which picks high); thinking off
    (enable_thinking / thinking false, reasoning_effort none, reasoning.enabled false) = no_think. Tool calls are GLM-shaped with suffixed tags."""
    name = "hy4"

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        cfg = Path(model_dir) / "tokenizer_config.json"
        jinja = Path(model_dir) / "chat_template.jinja"
        self.template = (
            template
            or getattr(tokenizer, "chat_template", None)
            or (json.loads(cfg.read_text()).get("chat_template") if cfg.is_file() else None)
            or (jinja.read_text() if jinja.is_file() else None)
        )
        if not isinstance(self.template, str) or not self.template:
            raise ChatError(f"no chat template in {model_dir}")
        self.suffix = hy4_suffix(self.template)
        self.efforts = hy4_efforts(self.template)
        self.think_tags = (f"<think{self.suffix}>", f"</think{self.suffix}>")
        self.defaults = dict(defaults or {})
        self.vision = None

    def _effort(self, value: Any, where: str) -> str:
        e = HY4_EFFORT_ALIASES.get(value, value) if isinstance(value, str) else value
        if e not in HY4_EFFORTS:
            raise ChatError(f"{where}: {value!r}, should be no_think / low / high / max")
        if e not in self.efforts:                                      # a level this template lacks: the next one up, else its highest
            rank = HY4_EFFORTS.index
            e = next((x for x in self.efforts if rank(x) > rank(e)), self.efforts[-1])
        return e

    def options(self, body: dict) -> dict:
        """The template kwargs of a request: chat_template_kwargs, then body fields, then `reasoning` ({"enabled", "effort"}), then the server
        defaults. `preserved_thinking` (or its negation `clear_thinking`) passes through; the template defaults it to `tools` being declared."""
        ctk = body.get("chat_template_kwargs") or {}
        if not isinstance(ctk, dict):
            raise ChatError("chat_template_kwargs must be an object")
        try:
            thinking = ds41_chat._switch(ctk)
            if thinking is None:
                thinking = ds41_chat._switch(body)
        except ds41_chat.ChatFormatError as e:
            raise ChatError(str(e)) from None
        pick = lambda key: ctk[key] if ctk.get(key) is not None else body.get(key)     # noqa: E731
        effort = pick("reasoning_effort")
        r = body.get("reasoning")
        if r is not None and not isinstance(r, dict):
            raise ChatError("reasoning must be an object")
        r = r or {}
        if thinking is None and isinstance(r.get("enabled"), bool):
            thinking = r["enabled"]
        if effort is None and HY4_EFFORT_ALIASES.get(r.get("effort"), r.get("effort")) in HY4_EFFORTS:    # an unknown reasoning.effort is ignored, never a 400
            effort = r["effort"]
        if thinking is None and effort is None:                        # the server's switch is for a request that says nothing
            thinking = ds41_chat._switch(self.defaults)
        if effort is None and thinking is not False:
            effort = self.defaults.get("reasoning_effort")
        kw: dict = {}
        if effort is not None:
            kw["reasoning_effort"] = self._effort(effort, "reasoning_effort")
        if thinking is False:
            kw["reasoning_effort"] = "no_think"
        elif thinking is True and kw.get("reasoning_effort") == "no_think":     # thinking asked for explicitly: the template's default level
            kw.pop("reasoning_effort")
        keep = pick("preserved_thinking")
        if keep is None and pick("clear_thinking") is not None:
            keep = not pick("clear_thinking")
        if keep is not None:
            if not isinstance(keep, bool):
                raise ChatError("preserved_thinking / clear_thinking must be boolean")
            kw["preserved_thinking"] = keep
        return kw

    def render(self, body: dict) -> Rendered:
        tools = body.get("tools")
        tc = body.get("tool_choice")
        parse_tools = tc != "none"
        block = (f"<tool_calls{self.suffix}>", f"<tool_call{self.suffix}>") if tools and not parse_tools else ()
        forced, fname = None, None                                  # a call is forced: the prompt ends inside the call, so a text answer is not a possible continuation
        if tools and (tc == "required" or isinstance(tc, dict)):
            names = [(t.get("function") or t).get("name") for t in tools]
            if isinstance(tc, dict):
                fname = (tc.get("function") or {}).get("name")
                if fname not in names:
                    raise ChatError(f"tool_choice names {fname!r}, which is not in tools")
            elif len(names) == 1:
                fname = names[0]
            forced = f"<tool_calls{self.suffix}><tool_call{self.suffix}>" + (fname or "")
        kw = self.options(body)
        if forced:
            kw["reasoning_effort"] = "no_think"                     # a forced call needs no thinking: the prompt ends in the call itself
        from .inkling2 import media_parts                          # this family reads text only: an image, a recording or a document becomes one text note instead of a 400
        only = None if self.vision is None else ("audio", "file", "video")     # a served vision tower: the template writes each image's placeholder
        messages = _glm_messages(media_parts(body.get("messages"), only=only))
        images = []
        if self.vision is not None:
            messages, images = split_images(messages)
            if images:
                kw["parts"] = True
        prompt = render_jinja(self.template, messages, tools, **kw)
        if forced:
            prompt += forced                                        # no newline: the template writes a call right after </think>
        cuts = jinja_cut_texts(self.template, messages, tools, prompt, **kw)
        return Rendered(prompt, prompt.endswith(self.think_tags[0]), parse_tools, tools,
                        {"reasoning_effort": kw.get("reasoning_effort", "high"), "start": forced}, cut_texts=cuts, images=images, block=block,
                        answer=tag_shape(prompt, self.template, (f"<tool_calls{self.suffix}>", f"<tool_call{self.suffix}>") if tools and parse_tools else (),
                                         self.think_tags))

    def parser(self, r: Rendered):
        return Hy4Parser(r.thinking_first, r.parse_tools, r.tools, start=(r.opts or {}).get("start"), suffix=self.suffix)


# ------------------------------------------------------------------------------------------------ ds41
