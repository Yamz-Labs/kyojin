# SPDX-License-Identifier: MIT
"""kyojin_core.chat.base: what every chat family shares. Pure Python (jinja2 only): no mlx, no torch, no tokenizer library.
ChatError (HTTP 400), Rendered (what a family hands the engine), the sandboxed Jinja environment of transformers' apply_chat_template, content-part helpers, reuse-point (cut) helpers."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class ChatError(ValueError):
    """The request cannot be rendered (HTTP 400)."""


@dataclass
class Rendered:
    prompt: str
    thinking_first: bool = False                    # the prompt ends inside a reasoning block
    parse_tools: bool = True
    tools: list | None = None
    opts: dict = field(default_factory=dict)
    cut_texts: list = field(default_factory=list)   # text prefixes of `prompt` that are safe reuse points (see token_cuts)
    images: list = field(default_factory=list)      # DS4.1: image records in prompt order, one placeholder each in `prompt`
    block: tuple = ()                               # tool_choice none with the tools kept in the prompt: the call openers the reply may not write
    answer: tuple = ()                              # where a response_format grammar starts (answer_shape); () = at the first token

    def __post_init__(self):
        self.parse_tools = bool(self.parse_tools and self.tools)     # no tool declared: nothing the reply writes is a call



QUOTES = "\"'`"           # a think close tag between two of one of these is quoted text, not the end of the block


def answer_shape(close: str = "", open_: str = "", opens: tuple = (), thinking: bool = False) -> tuple:
    """Rendered.answer: (think close mark, think open mark the model may write itself, call openers, the reply starts inside a think block)"""
    close = close if thinking or open_ else ""
    return (close, open_, tuple(opens), bool(thinking)) if close or opens else ()


def tag_shape(prompt: str, template: str, opens: tuple, tags: tuple = ("<think>", "</think>")) -> tuple:
    """answer_shape of a <think>-tag template: inside the block when the prompt ends in the open tag; the model may open one itself when the
    template knows the tag and the prompt did not just close it"""
    tail = prompt.rstrip()
    thinking = tail.endswith(tags[0])
    may_open = not thinking and tags[0] in (template or "") and not tail.endswith(tags[1])
    return answer_shape(tags[1], tags[0] if may_open else "", opens, thinking)


def think_close(family) -> str:
    """what the server writes to end a think block and let the model answer: the family's close tag, plus the answer's header where the format
    needs one (`resume_close`)"""
    return getattr(family, "resume_close", None) or think_tags(family)[1]


def think_tags(family) -> tuple:
    """(open, close) think tags of a chat family: `think_tags` on the family (Hy4: <think:6124c78e>), else <think> / </think> (qwen, glm, ds41, generic)."""
    return tuple(getattr(family, "think_tags", None) or ("<think>", "</think>"))




class _GenerationTag(Extension):
    """{% generation %}...{% endgeneration %} (transformers' AssistantTracker): marks the assistant span for training masks; rendering keeps the body as is."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


_NOW: ContextVar = ContextVar("chat_now", default=None)
_clock = datetime.now


class ConversationDates:
    """strftime_now frozen per conversation: a date that moves at midnight rewrites the system prompt and loses the whole prompt cache.
    The key is the first turn (leading system messages + the message after them). A first turn takes the current time; a continuation
    (there is an assistant message) reads the one its conversation started with."""

    def __init__(self, size: int = 4096):
        self.seen: OrderedDict = OrderedDict()
        self.size, self.lock = size, threading.Lock()

    @contextmanager
    def frozen(self, messages):
        now = _clock()
        if isinstance(messages, list) and messages:
            roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
            end = next((i for i, r in enumerate(roles) if r not in ("system", "developer")), len(roles) - 1) + 1
            key = hashlib.sha256(json.dumps(messages[:end], sort_keys=True, default=str).encode()).digest()
            with self.lock:
                if "assistant" in roles:
                    now = self.seen.get(key, now)
                self.seen[key] = now
                self.seen.move_to_end(key)
                while len(self.seen) > self.size:
                    self.seen.popitem(last=False)
        token = _NOW.set(now)
        try:
            yield
        finally:
            _NOW.reset(token)


def _template_env() -> Any:
    """Same environment as transformers' apply_chat_template (and the box servers)."""
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", _GenerationTag])
    env.filters["tojson"] = lambda value, ensure_ascii=False, indent=None, separators=None, sort_keys=False: \
        json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def raise_exception(msg):
        raise ChatError(str(msg))
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: (_NOW.get() or _clock()).strftime(fmt)     # transformers' global (gpt-oss harmony template)
    return env


_COMPILED: dict = {}


def _compiled(template: str):
    hit = _COMPILED.get(template)
    if hit is None:
        hit = _COMPILED[template] = _template_env().from_string(template)
    return hit


ASSETS = Path(__file__).with_name("assets")


def pack_template(text: str | None) -> str | None:
    """the template a pack's own chat template is served with: the engine's extended copy of that exact text when assets/template_overlays.json lists
    its sha256 (e.g. Qwen: the model's own template with its effort line moved to the prompt tail), else the text unchanged. Content decides,
    not the model name; an explicit --chat-template never goes through this."""
    if not text:
        return text
    try:
        table = json.loads((ASSETS / "template_overlays.json").read_text())
    except (OSError, ValueError):
        return text
    name = table.get(__import__("hashlib").sha256(text.encode()).hexdigest())
    return (ASSETS / name).read_text() if isinstance(name, str) and (ASSETS / name).is_file() else text


def _json_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def fill_call_arguments(messages: Any) -> Any:
    """History tool calls whose arguments are "", blank, null or absent carry none: "{}", the text every renderer reads. A new list only where
    something changed; anything that is not a list of messages is returned as it is, for the renderer to judge."""
    def empty(call) -> bool:
        fn = call.get("function") if isinstance(call, dict) else None
        args = fn.get("arguments") if isinstance(fn, dict) else 0
        return args is None or (isinstance(args, str) and not args.strip())

    def filled(m):
        calls = m.get("tool_calls") if isinstance(m, dict) else None
        if not isinstance(calls, list) or not any(map(empty, calls)):
            return m
        return {**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": "{}"}} if empty(c) else c for c in calls]}

    if not isinstance(messages, list):
        return messages
    out = [filled(m) for m in messages]
    return messages if all(a is b for a, b in zip(out, messages)) else out


def _text(content: Any) -> str:
    """OpenAI content (string, null or a list of parts) -> text. This server is text only."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in ("text", "input_text"):
                out.append(part.get("text", ""))
            else:
                kind = part.get("type") if isinstance(part, dict) else None
                raise ChatError(f"unsupported content part: {kind!r} is not supported by this server (it reads text only)")
        return "".join(out)
    raise ChatError("message content must be a string or an array of parts")


def resolve_tool_name(name: str, names) -> str:
    """A declared name is kept (namespaced ones too). `tool.method` of no declared name, with `tool` declared, is a call of `tool` (models invent
    the suffix). Anything else comes back as it was, for the caller to refuse."""
    if not isinstance(name, str) or name in names:
        return name
    prefix = name.split(".", 1)[0]
    return prefix if prefix in names else name


def partial_suffix(buf: str, markers) -> int:
    """Length of the longest suffix of buf that is a proper prefix of one of the markers (held back until the next chunk decides)."""
    best, end = 0, len(buf)
    for marker in markers:
        i = buf.find(marker[0], max(0, end - len(marker) + 1)) if marker else -1      # most chunks hold no first character of a marker: one find
        while 0 <= i < end - best:
            if marker.startswith(buf[i:]):
                best = end - i
                break
            i = buf.find(marker[0], i + 1)
    return best


def split_images(messages: Any) -> tuple[Any, list]:
    """Flag visiongen: image parts of the messages -> (messages whose image parts are {"type": "image"} so the pack's own template places its
    placeholder, the image records in message / part order). Messages without an image part are returned as they are."""
    from .ds41_render import IMAGE_PART_TYPES, ChatFormatError, _image_record
    if not isinstance(messages, list):
        return messages, []
    out, records = [], []
    for m in messages:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES for p in c):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES:
                    try:
                        records.append(_image_record(p))
                    except ChatFormatError as exc:
                        raise ChatError(str(exc)) from exc
                    parts.append({"type": "image"})
                elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                    parts.append({"type": "text", "text": p.get("text", "")})
                elif isinstance(p, str):
                    parts.append({"type": "text", "text": p})
                else:
                    raise ChatError("only text and image content parts are supported")
            m = dict(m, content=parts)
        out.append(m)
    return out, records


def _has_image(content: Any) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image" and "text" not in p for p in content)


def render_jinja(template: str, messages: list, tools: list | None, generation: bool = True, parts: bool = False, none_tools: bool = False, **kwargs: Any) -> str:
    """The model's own Jinja chat template. Tool-call arguments go to the template as dicts (OpenAI sends JSON strings)."""
    if not isinstance(messages, list) or not messages:
        raise ChatError("messages must be a non-empty array")
    fixed = []
    for m in fill_call_arguments(messages):
        if not isinstance(m, dict):
            raise ChatError("each message must be an object")
        if not (parts and _has_image(m.get("content"))):                             # parts (visiongen): a message with an image keeps its part list for the template
            m = dict(m, content=_text(m.get("content")))
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("tool_calls"):
            m["tool_calls"] = [
                dict(c, function=dict(c["function"], arguments=_json_value(c["function"]["arguments"])))
                if isinstance(c.get("function", {}).get("arguments"), str) else c
                for c in m["tool_calls"]]
        fixed.append(m)
    tl = (tools or None) if none_tools else (tools or [])          # none_tools: no tools = None, as transformers' apply_chat_template (Llama 3 tests `tools is not none`)
    try:
        return _compiled(template).render(messages=fixed, tools=tl, add_generation_prompt=generation, **kwargs)
    except TypeError:                                              # a template that joins the arguments to its text (DeepSeek V3) wants them as JSON strings
        as_text = [dict(m, tool_calls=[dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"], ensure_ascii=False)))
                                       if isinstance((c.get("function") or {}).get("arguments"), (dict, list)) else c for c in m["tool_calls"]])
                   if m.get("tool_calls") else m for m in fixed]
        if as_text == fixed:
            raise
        return _compiled(template).render(messages=as_text, tools=tl, add_generation_prompt=generation, **kwargs)


def turn_cuts_max() -> int:
    """earlier turn boundaries of a conversation offered as cuts besides the system lead and the prompt end (jinja_cut_texts):
    8 (spread evenly over the conversation, the newest always in)"""
    return 8


def _turn_bounds(messages: list, lead: int) -> list:
    """message indices i past the lead where a non-assistant message starts (the conversation up to i is a finished turn, the reuse point of
    an edit of message i or later): at most turn_cuts_max(), evenly spread, the last one always in. A request that re-reads a conversation
    from its system lead (the kept session was evicted) marks these too, so a later edit in the middle still restores the turn before it
    (else it fell back to the system lead: 8K agent edit reused 0.157 of the prompt instead of 0.258)."""
    k = turn_cuts_max()
    if k <= 0:
        return []
    idx = [i for i in range(lead + 1, len(messages)) if isinstance(messages[i], dict) and messages[i].get("role") != "assistant"]
    if len(idx) <= k:
        return idx
    step = len(idx) / k
    return sorted({idx[min(len(idx) - 1, int(round((j + 1) * step)) - 1)] for j in range(k)})


def jinja_cut_texts(template: str, messages: list, tools: list | None, prompt: str, **kw: Any) -> list:
    """Reuse points of a jinja render: the leading system / developer messages (+ tools) shared by every session of a client, and the whole
    conversation without the generation prompt (the next turn starts with exactly that text). Only texts that are a prefix of `prompt` (or `prompt`
    itself, for templates whose prompt has no generation part) count."""
    return render_cut_texts(lambda msgs: render_jinja(template, msgs, tools, generation=False, **kw), messages, prompt)


def _lead_probe(render_open, lead: list) -> str:
    """the text shared by every conversation that starts with `lead` (system / developer messages + tools), for a template that refuses a conversation
    without a user turn (Qwen: "No user query found"): render the lead + two different user messages and keep their common prefix (it ends where the user
    text starts, e.g. after `<|im_start|>user\\n`). token_cuts still keeps it only when the real prompt's tokens start with it. "" when no probe renders."""
    try:
        a = render_open(list(lead) + [{"role": "user", "content": "A"}])
        b = render_open(list(lead) + [{"role": "user", "content": "B"}])
    except Exception:                                                                # noqa: BLE001
        return ""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


def render_cut_texts(render_open, messages: list, prompt: str) -> list:
    """jinja_cut_texts for any renderer: `render_open(msgs)` renders a conversation prefix without the generation prompt (a family with its own
    renderer passes it; one without cuts makes every turn of a session a full re-prefill: ernie55 agent replay reused 0 of the prompt)."""
    lead = 0
    while lead < len(messages) and isinstance(messages[lead], dict) and messages[lead].get("role") in ("system", "developer"):
        lead += 1
    out = []
    for msgs in ([messages[:lead]] if 0 < lead < len(messages) else []) + [messages[:i] for i in _turn_bounds(messages, lead)] + [messages]:
        try:
            t = render_open(msgs)
        except Exception:                                                            # noqa: BLE001  (a template that needs a user turn)
            t = _lead_probe(render_open, msgs) if msgs is not messages and msgs and all(m.get("role") in ("system", "developer") for m in msgs if isinstance(m, dict)) else ""
        if t and prompt.startswith(t):                                              # t == prompt: a template without a generation prompt (the model
            out.append(t)                                                           # opens its own turn): token_cuts cuts one token before its end
    lead_cut = out[0] if (0 < lead < len(messages) and out) else ""
    if lead < len(messages):                                                        # tools placed after system lead (Mistral 5) or tools with no system message
        probe = _lead_probe(render_open, messages[:lead])
        if probe and len(probe) - len(lead_cut) >= 32 and prompt.startswith(probe) and probe not in out:
            out.append(probe)
    return out


def token_cuts(cut_texts: list, ids: list, encode, locate=None) -> list:
    """Token positions of the cut texts: sorted, only those whose token ids are an exact proper prefix of `ids` (a merge at the boundary drops the cut).
    locate(t) (prompt_ids.PromptIds): the same answer without encoding `t` from its start: its token count, 0 = not a prefix, None = encode it."""
    out = set()
    for t in cut_texts:
        n = locate(t) if locate is not None else None
        if n is not None:
            if 0 < n < len(ids):
                out.add(n)
            elif 1 < n == len(ids):
                out.add(n - 1)
            continue
        try:
            c = encode(t)
        except Exception:                                                            # noqa: BLE001
            continue
        if 0 < len(c) < len(ids) and list(ids[:len(c)]) == list(c):
            out.add(len(c))
        elif 1 < len(c) == len(ids) and list(ids) == list(c):                       # the whole prompt is the next turn's start: the state one token
            out.add(len(c) - 1)                                                     # before the end (the last token is read to start the reply)
    return sorted(out)



def split_resume(body: dict) -> tuple[dict, str | None]:
    """Resume a reasoning block (body "continue_final_message": true): the last message is an assistant turn holding only `reasoning_content` (no
    content, no tool calls). Returns (body without that turn, the reasoning prefix); (body, None) when the flag is off."""
    if body.get("continue_final_message") is not True:
        return body, None
    msgs = body.get("messages")
    last = msgs[-1] if isinstance(msgs, list) and msgs else None
    if not isinstance(last, dict) or last.get("role") != "assistant":
        raise ChatError("continue_final_message needs an assistant message last")
    prefix = last.get("reasoning_content")
    if not isinstance(prefix, str) or not prefix or last.get("content") or last.get("tool_calls"):
        raise ChatError("continue_final_message: the last assistant message must hold only a non-empty reasoning_content")
    return {**body, "messages": msgs[:-1]}, prefix


def render_resume(family, body: dict) -> Rendered:
    """family.render(body), or for a resume request the prompt of the conversation so far with the reasoning prefix right after the open think tag
    (the reply streams the continuation only). The cut texts stay valid: they are prefixes of the prompt before the prefix."""
    body, prefix = split_resume(body)
    r = family.render(body)
    if prefix is None:
        return r
    if not r.thinking_first or r.prompt.rstrip().endswith(think_tags(family)[1]):
        raise ChatError("continue_final_message: this request does not end inside an open think block (thinking is off?)")
    r.prompt += prefix
    return r



def think_token_ids(tokenizer, family) -> tuple | None:
    """(open id, close id) of the family's think tags when the tokenizer holds each as one token, else None (flag spec_typical_phase)."""
    ids = []
    for t in think_tags(family):
        try:
            i = tokenizer.convert_tokens_to_ids(t)
        except Exception:                                                            # noqa: BLE001
            return None
        if not isinstance(i, int) or i < 0 or i == getattr(tokenizer, "unk_token_id", None):
            return None
        ids.append(i)
    return tuple(ids)

