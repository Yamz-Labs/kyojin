# SPDX-License-Identifier: MIT
"""DS4.1 chat family (kyojin_core.chat): prompt by ds41_render, reply by ds41_parse. Vision is injected (`vision=` any object with available(); none = images become a refusal at render)."""
from __future__ import annotations

from typing import Any

from . import ds41_parse, ds41_render as ds41_chat
from .base import ChatError, Rendered, answer_shape
from kyojin_core.chat.family_base import FamilyBase


class Ds41Family(FamilyBase):
    name = "ds41"

    def __init__(self, tokenizer=None, model_dir: str = "", template: str | None = None, defaults: dict | None = None, vision=None):
        d = defaults or {}
        self.thinking = d.get("thinking", True)
        self.effort = d.get("reasoning_effort", ds41_chat.DEFAULT_EFFORT)
        self.vision = vision                                           # injected by the backend that owns a tower (None: no image input)

    def render(self, body: dict) -> Rendered:
        tools = body.get("tools")
        tc = body.get("tool_choice")
        parse_tools = tc != "none"
        block = (ds41_chat._special(ds41_chat.DSML),) if tools and not parse_tools else ()
        forced, fname = None, None                                     # a call is forced: the prompt ends inside the call, so a text answer is not a possible continuation
        if tools and (tc == "required" or isinstance(tc, dict)):
            names = [(t.get("function") or t).get("name") for t in tools]
            if isinstance(tc, dict):
                fname = (tc.get("function") or {}).get("name")
                if fname not in names:
                    raise ChatError(f"tool_choice names {fname!r}, which is not in tools")
            elif len(names) == 1:
                fname = names[0]
            forced = ("invoke", fname) if fname else ("invoke_name",)
        images = []
        try:
            opts = ds41_chat.chat_options(body, self.thinking, self.effort)
            kw = dict(thinking=opts.thinking, reasoning_effort=opts.effort, drop_thinking=opts.drop_thinking, history_thinking=opts.history_thinking,
                      effort_placement=opts.effort_placement, response_format=body.get("response_format"))
            from .inkling2 import media_parts                          # images stay with the vision tower; audio and file parts become one text note each
            messages = media_parts(body.get("messages"), only=("audio", "file"))
            if self.vision is not None and self.vision.available():
                prompt, images = ds41_chat.render_chat_vl(messages, tools, **kw)
            else:
                prompt = ds41_chat.render_chat(messages, tools, **kw)
            if forced:                                                 # a forced call needs no thinking: close the block at the tail, the prefix stays as under auto
                if prompt.endswith(ds41_chat.THINK_OPEN):
                    prompt = prompt[:-len(ds41_chat.THINK_OPEN)] + ds41_chat._special(ds41_chat.THINK_CLOSE)
                prompt += ds41_chat.forced_call_open(fname)
        except ds41_chat.ChatFormatError as exc:
            raise ChatError(str(exc)) from exc
        return Rendered(prompt, opts.thinking and not forced, parse_tools, tools, {"thinking": opts.thinking, "start": forced},
                        self._cut_texts(body, tools, opts, prompt), images, block,
                        answer_shape(ds41_chat.THINK_CLOSE, opens=(ds41_chat._join_prompts(["<", ds41_chat._special(ds41_chat.DSML)]),) if tools and parse_tools else (),
                                     thinking=opts.thinking and not forced))

    @staticmethod
    def _cut_texts(body: dict, tools, opts, prompt: str) -> list:
        """The system block (leading system messages + tools) and the conversation without the generation header (ASSISTANT_SP + think tag)."""
        msgs, out = body.get("messages"), []
        lead = 0
        while lead < len(msgs) and isinstance(msgs[lead], dict) and msgs[lead].get("role") in ("system", "developer"):
            lead += 1
        if lead < len(msgs) and (lead > 0 or tools or body.get("response_format") is not None):
            try:                                                       # the renderer wants a user turn last: add an empty one, cut before it
                t = ds41_chat.render_chat(msgs[:lead] + [{"role": "user", "content": ""}], tools, thinking=opts.thinking, reasoning_effort=opts.effort,
                                          drop_thinking=opts.drop_thinking, history_thinking=opts.history_thinking,
                                          effort_placement=opts.effort_placement, response_format=body.get("response_format"))
                out.append(t[:t.rindex(ds41_chat.USER_SP)])
            except (ds41_chat.ChatFormatError, ValueError):
                pass
        for tag in (ds41_chat.THINK_OPEN + ds41_chat.THINK_CLOSE, ds41_chat.THINK_OPEN, ds41_chat.THINK_CLOSE):
            if prompt.endswith(ds41_chat.ASSISTANT_SP + tag):
                head = prompt[:-len(ds41_chat.ASSISTANT_SP + tag)]
                tail_line = ds41_chat.SYSTEM_SP + ds41_chat.effort_line(opts.effort)
                if opts.thinking and head.endswith(tail_line):         # effort at the tail: the stable prefix ends before it
                    head = head[:-len(tail_line)]
                out.append(head)
        return [t for t in out if t and t != prompt and prompt.startswith(t)]

    def parser(self, r: Rendered):
        return ds41_parse.StreamParser(r.thinking_first, r.parse_tools, r.tools, start=(r.opts or {}).get("start"))
