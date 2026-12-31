# SPDX-License-Identifier: MIT
"""Mistral 5 chat family (model_type mistral_large5, tekken v15): the prompt exactly as mistral_common 1.13 encode_chat_completion renders it, the reply parsed
for [THINK] reasoning and [TOOL_CALLS]name[ARGS]{json} calls. Checked token for token by tests/models/test_mistral5_golden.py (~270 requests, 215 strings).

  <s>[SYSTEM_PROMPT]sys[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
  [INST]user[/INST][THINK]r[/THINK]answer</s>[INST]..[/INST][TOOL_CALLS]name[ARGS]{json}[TOOL_CALLS]name2[ARGS]{json}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]..

Rules ported from the reference (normalizer V15 + encoder V15):
  * system / developer messages stay where they are, one block each; tools and settings sit right before the FIRST user message (after any system block);
    with no user message at all neither is written.
  * consecutive same-role messages merge (text joined by a blank line); tool results are sorted by the order of the calls they answer; a call's arguments are
    re-serialised with json.dumps(ensure_ascii=False) (empty -> {}, text that is not JSON -> a JSON string).
  * settings = json of {"reasoning_effort": low|high|max (default high), "json_schema": schema when response_format asks for one}, keys sorted.
  * a literal "[INST]" typed by a user or returned by a tool is plain text, never a control token: the prompt is a _Prompt whose control spans are marked.
Images: one [IMG] placeholder per image in the prompt (the tower expands it to the patch grid, [IMG_BREAK] / [IMG_END] included); the records go in Rendered.images.
A tool result's images sit inside its own [TOOL_RESULTS] block, in the order of its parts.
reasoning_effort: chat_template_kwargs > request > reasoning.effort > family default; absent = high (as the reference builder does).
Thinking off (reasoning_effort "none", enable_thinking / thinking false, reasoning.enabled false): the template has no such mode, so the prompt asks for the lowest
effort ("low") and the reply's [THINK] block is read but not returned (no reasoning_content, no think text in content).
tool_choice required / a named function: the prompt ends in [TOOL_CALLS] (+ name [ARGS]) and the reply comes back as a call (forced_call.forced picks the name).
tool_choice "none": the tools stay in the prompt (prompt cache), [TOOL_CALLS] is masked in the reply (Rendered.block).
Beyond the reference (it refuses these): an assistant message with prefix true last is continued, not closed."""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from . import forced_call
from .base import ChatError, Rendered, answer_shape, partial_suffix, render_cut_texts
from .ds41_render import IMAGE_PART_TYPES, ChatFormatError, _image_record, _join_prompts, _Prompt, _special
from kyojin_core.chat.family_base import FamilyBase
from kyojin_core.chat.events import ParserBase
from .reasoning import reasoning_options

THINK = ("[THINK]", "[/THINK]")
EFFORTS = ("low", "high", "max")
DEFAULT_EFFORT = "high"
# OpenAI-style levels the template has no word for: medium (the common client default) -> high, minimal -> low
EFFORT_ALIASES = {"medium": "high", "minimal": "low"}
IMAGE = "[IMG]"
_TEXT_TYPES = ("text", "input_text", "output_text")
_ROLES = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant", "tool": "tool"}


# ------------------------------------------------------------------------------------------------ content
def _chunks(content: Any) -> list:
    """OpenAI content -> [("text", s) | ("image", record) | ("think", s)]"""
    if content is None:
        return []
    if isinstance(content, str):
        return [("text", content)]
    if not isinstance(content, list):
        raise ChatError("message content must be a string or an array of parts")
    out = []
    for p in content:
        if isinstance(p, str):
            out.append(("text", p))
        elif isinstance(p, dict) and p.get("type") in _TEXT_TYPES:
            out.append(("text", p.get("text") or ""))
        elif isinstance(p, dict) and p.get("type") == "thinking":
            t = p.get("thinking")
            out.append(("think", t if isinstance(t, str) else "".join(c.get("text", "") for c in t or [] if isinstance(c, dict))))
        elif isinstance(p, dict) and p.get("type") in IMAGE_PART_TYPES:
            try:
                out.append(("image", _image_record(p)))
            except ChatFormatError as e:
                raise ChatError(str(e)) from None
        else:
            kind = p.get("type") if isinstance(p, dict) else type(p).__name__
            raise ChatError(f"unsupported content part: {kind!r}")
    return out


def _aggregate(contents: list, msg_join: str = "\n\n", chunk_join: str = "") -> list:
    """the reference's _aggregate_content_chunks_impl: text of consecutive messages joined by `msg_join`, text chunks of one message by `chunk_join`,
    an image / think chunk ends the running text. Empty text is dropped. -> [("text", s) | ("image", rec) | ("think", s)]"""
    out: list = []
    cur: list = []

    def flush():
        if cur:
            out.append(("text", "".join(cur)))
            cur.clear()

    for content in contents:
        needs_sep = bool(cur)
        for kind, v in _chunks(content):
            if kind == "text":
                if not v:
                    continue
                join = "" if not cur else (msg_join if needs_sep else chunk_join)
                cur.append(join + v)
                needs_sep = False
            else:
                flush()
                out.append((kind, v))
    flush()
    return out


def _json_args(a: Any) -> str:
    """tool-call arguments -> the text the reference writes: parsed and dumped again (ensure_ascii False); empty -> {}; not JSON -> a JSON string"""
    if a is None or a == "":
        return "{}"
    if not isinstance(a, str):
        return json.dumps(a, ensure_ascii=False)
    try:
        return json.dumps(json.loads(a), ensure_ascii=False)
    except json.JSONDecodeError:
        return json.dumps(a, ensure_ascii=False)


def _tool_def(t: Any) -> dict:
    f = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
    if not isinstance(f, dict) or not f.get("name"):
        raise ChatError("tools: every tool needs a function name")
    return {"type": "function", "function": {"name": f["name"], "description": f.get("description") or "", "parameters": f.get("parameters") or {}}}


def _response_schema(response_format: Any) -> Any:
    """response_format -> the JSON schema the model settings carry (None = unconstrained)"""
    if not isinstance(response_format, dict):
        return None
    kind = response_format.get("type")
    if kind == "json_object":
        return {"anyOf": [{"type": "object"}, {"type": "array"}]}
    if kind == "json_schema":
        js = response_format.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else None
        if not isinstance(schema, dict):
            raise ChatError("response_format json_schema needs json_schema.schema")
        return schema
    return None


def _settings(effort: str | None, schema: Any) -> str:
    effort = effort or DEFAULT_EFFORT
    effort = EFFORT_ALIASES.get(effort, effort) if isinstance(effort, str) else effort
    if effort not in EFFORTS:
        raise ChatError(f"reasoning_effort {effort!r}: expected one of {', '.join(EFFORTS)}")
    d: dict = {"reasoning_effort": effort}
    if schema is not None:
        d["json_schema"] = schema
    return json.dumps({k: d[k] for k in sorted(d)}, ensure_ascii=False)


# ------------------------------------------------------------------------------------------------ normalise
def _normalise(messages: list) -> list:
    """the reference's _aggregate_messages: consecutive user / assistant / tool messages merged (system ones stay one block each), tool results sorted by
    the order of the calls they answer. -> [{"role": "system" | "user", "chunks"}, {"role": "assistant", "chunks", "calls", "prefix"}, {"role": "tool", "chunks"}]"""
    out: list = []
    group: list = []
    role = None
    call_ids: list = []

    def close():
        nonlocal call_ids
        if role == "system":
            for m in group:
                out.append({"role": "system", "chunks": _aggregate([m.get("content")])})
        elif role == "user":
            out.append({"role": "user", "chunks": _aggregate([m.get("content") for m in group])})
        elif role == "assistant":
            calls, contents = [], []
            for m in group:
                r = m.get("reasoning_content") if isinstance(m.get("reasoning_content"), str) else m.get("reasoning")
                contents.append([{"type": "thinking", "thinking": r}] + _as_parts(m.get("content")) if isinstance(r, str) and r else m.get("content"))
                for c in m.get("tool_calls") or []:
                    f = c.get("function") if isinstance(c, dict) else None
                    if not isinstance(f, dict) or not f.get("name"):
                        raise ChatError("tool_calls: every call needs function.name")
                    calls.append({"id": c.get("id"), "name": f["name"], "arguments": _json_args(f.get("arguments"))})
            out.append({"role": "assistant", "chunks": _aggregate(contents), "calls": calls, "prefix": any(m.get("prefix") is True for m in group)})
            call_ids = [c["id"] for c in calls]
        elif role == "tool":
            res = []
            for i, m in enumerate(group):
                res.append((i, m.get("tool_call_id"), _aggregate([m.get("content")], chunk_join="")))
            inf = len(call_ids) + 1
            res.sort(key=lambda r: (call_ids.index(r[1]) if r[1] in call_ids else inf, r[0]))
            out.extend({"role": "tool", "chunks": c} for _, _, c in res)
            call_ids = []
        group.clear()

    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in _ROLES:
            raise ChatError(f"unknown message role {m.get('role') if isinstance(m, dict) else m!r}")
        r = _ROLES[m["role"]]
        if r != role or r == "system":
            close()
            role = r
        group.append(m)
    close()
    return out


def _as_parts(content: Any) -> list:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content)


# ------------------------------------------------------------------------------------------------ render
def _content(chunks: list, images: list | None, think: bool = False) -> list:
    out: list = []
    for kind, v in chunks:
        if kind == "text":
            out.append(v)
        elif kind == "think":
            if not think:
                raise ChatError("thinking content belongs to assistant messages only")
            out += [_special(THINK[0]), v, _special(THINK[1])]
        else:
            if images is None:
                raise ChatError("image input is not supported here (no vision tower in this engine)")
            images.append(v)
            out.append(_special(IMAGE))
    return out


def render_prompt(messages: list, tools: list | None = None, reasoning_effort: str | None = None, response_format: Any = None,
                  images: list | None = None, strict: bool = True, forced: str | None = None) -> _Prompt:
    """the prompt of a conversation, a _Prompt (control tokens marked). `images` (a list) collects the image records in prompt order, None refuses image
    parts. strict: the conversation must end with a user / tool turn (or an assistant turn with prefix true); False renders any prefix (reuse points).
    forced: the prompt ends inside the call the model must write: "" = [TOOL_CALLS] (it picks the tool), a name = [TOOL_CALLS]name[ARGS] (tool_choice required / named)."""
    if not isinstance(messages, list) or not messages:
        raise ChatError("messages must be a non-empty array")
    msgs = _normalise(messages)
    settings = _settings(reasoning_effort, _response_schema(response_format))
    tools_json = json.dumps([_tool_def(t) for t in tools], ensure_ascii=False) if tools else None
    if strict and (not msgs or msgs[-1]["role"] == "assistant" and not msgs[-1]["prefix"]):
        raise ChatError("the conversation must end with a user or tool message (or an assistant message with prefix true)")
    first_user = next((i for i, m in enumerate(msgs) if m["role"] == "user"), None)
    parts: list = [_special("<s>")]
    for i, m in enumerate(msgs):
        role = m["role"]
        if role == "system":
            parts += [_special("[SYSTEM_PROMPT]"), *_content(m["chunks"], images), _special("[/SYSTEM_PROMPT]")]
        elif role == "user":
            if i == first_user:
                if tools_json:
                    parts += [_special("[AVAILABLE_TOOLS]"), tools_json, _special("[/AVAILABLE_TOOLS]")]
                parts += [_special("[MODEL_SETTINGS]"), settings, _special("[/MODEL_SETTINGS]")]
            chunks = m["chunks"]
            if len(chunks) >= 2 and chunks[-1][0] == "image" and all(k == "text" for k, _ in chunks[:-1]):
                chunks = [chunks[-1], *chunks[:-1]]                       # the reference puts a trailing image first
            parts += [_special("[INST]"), *_content(chunks, images), _special("[/INST]")]
        elif role == "assistant":
            chunks = m["chunks"]
            if len(chunks) == 1 and chunks[0][0] == "text":
                chunks = [("text", chunks[0][1].rstrip(" "))]               # a plain-text reply loses its trailing spaces (the reference), a content list does not
            parts += _content(chunks, images, think=True)
            for c in m["calls"]:
                parts += [_special("[TOOL_CALLS]"), c["name"], _special("[ARGS]"), c["arguments"]]
            if not m["prefix"]:
                parts.append(_special("</s>"))
        else:
            parts += [_special("[TOOL_RESULTS]"), *_content(m["chunks"], images), _special("[/TOOL_RESULTS]")]   # images stay in place (no image-first)
    if forced is not None:
        if msgs[-1]["role"] == "assistant":
            raise ChatError("tool_choice required / named cannot continue an assistant message (prefix true)")
        parts += [_special("[TOOL_CALLS]")] + ([forced, _special("[ARGS]")] if forced else [])
    return _join_prompts(parts)


# ------------------------------------------------------------------------------------------------ reply parser
from .argstream import Strings, resolve_tool_name, tool_schemas

_NAME = re.compile(r"[\w.:/-]+")
_CALL = re.compile(r"\s*\[TOOL_CALLS\]([^\[\]\s]+)\[ARGS\]\s*")
_MARKS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")


def new_call_id() -> str:
    return uuid.uuid4().hex[:9]                                                 # the reference's id shape: 9 alphanumeric characters


class Mistral5Parser(ParserBase):
    """Reply of the model: [THINK]reasoning[/THINK]answer, then any number of [TOOL_CALLS]name[ARGS]{json} (a call ends at the next [TOOL_CALLS]
    outside a JSON string, or at the end of the reply). Reasoning / content stream as they come; a call streams its arguments as written. Never raises:
    a call whose [ARGS] never came goes out as content; `truncated` is set when the reply stopped inside a call or its arguments are not JSON.
    parse_tools False (tool_choice none): [TOOL_CALLS] is plain content."""

    def __init__(self, tools: list | None = None, parse_tools: bool = True, reasoning_first: bool = False, start: str = "", hide_reasoning: bool = False):
        self.parse_tools = parse_tools
        self.schemas = tool_schemas(tools)
        self.hide_reasoning = hide_reasoning                                # thinking off: the [THINK] block is consumed, never emitted
        self.mode = "reasoning" if reasoning_first else "content"          # content | reasoning | name | args
        self.buf = ""
        self.name = ""
        self.thought = ""                                                   # the open reasoning block
        self.args = ""
        self.ws = ""                                                        # blanks after the last non-blank argument character (dropped at the end of a call)
        self.scan: Strings | None = None
        self.n_calls = 0
        self.ended = False
        self.truncated = False
        self._pre: list = []
        self._pre = self.feed(start) if start else []                 # a forced call: the prompt already holds its head, the call opens with the first event

    @property
    def think_mode(self) -> str:
        return "tool" if self.mode in ("name", "args") else self.mode

    def _marks(self) -> tuple:
        if self.mode == "reasoning":
            return ("[/THINK]",)
        if self.mode == "name":
            return ("[ARGS]", "[TOOL_CALLS]")
        if self.mode == "args":
            return ("[TOOL_CALLS]",)
        return _MARKS[:2] if not self.parse_tools else _MARKS[:3]           # a stray [ARGS] outside a call is text

    def _text(self, s: str, out: list) -> None:
        if not s:
            return
        if self.mode in ("content", "reasoning"):
            if self.mode == "reasoning":
                self.thought += s
            if not (self.hide_reasoning and self.mode == "reasoning"):
                out.append((self.mode, s))
        elif self.mode == "name":
            self.name += s
        else:
            body = self.ws + s
            keep = body.rstrip()
            self.ws = body[len(keep):]
            if keep:
                self.args += keep
                out.append(("tool_args", self.n_calls - 1, keep))

    def _end_call(self, out: list) -> None:
        if self.mode == "args":
            try:
                json.loads(self.args)
            except json.JSONDecodeError:
                self.truncated = True
            out.append(("tool_end", self.n_calls - 1))
        elif self.mode == "name":                                           # [TOOL_CALLS]name with no [ARGS]: not a call
            out.append(("content", "[TOOL_CALLS]" + self.name))
        self.mode, self.name, self.args, self.ws, self.scan = "content", "", "", "", None

    def _hit(self, mark: str, out: list) -> None:
        if mark == "[THINK]":
            self.mode, self.thought = "reasoning", ""
        elif mark == "[/THINK]":
            self.mode = "content"
        elif mark == "[TOOL_CALLS]":
            self._end_call(out)
            self.mode = "name"
        elif mark == "[ARGS]":
            name = resolve_tool_name(self.name.strip(), self.schemas) if self.schemas else self.name.strip()
            if self.schemas and name not in self.schemas and not (_NAME.fullmatch(self.name) and self.buf.lstrip().startswith("{")):
                out.append(("content", "[TOOL_CALLS]" + self.name + "[ARGS]"))
                self.mode, self.name = "content", ""
                return
            self.n_calls += 1
            out.append(("tool_start", self.n_calls - 1, new_call_id(), name, None))
            self.mode, self.args, self.ws, self.scan = "args", "", "", Strings()

    def feed(self, text: str, final: bool = False) -> list:
        out: list = self._pre
        self._pre = []
        if self.ended:
            return out
        self.buf += text
        while self.buf and not self.ended:
            marks = self._marks()
            if self.mode == "args":
                if self.scan is None:
                    self.scan = Strings()
                hit = self.scan.find(self.buf, marks)
                if hit is None:
                    n = len(self.buf) if final else self.scan.pos
                    self._text(self.buf[:n], out)
                    self.buf, self.scan.pos = self.buf[n:], 0
                    break
            else:
                hits = [(self.buf.find(m), m) for m in marks if m in self.buf]
                hit = min(hits) if hits else None
            if hit is not None:
                if hit[1] == "[ARGS]" and not final and not self.buf[hit[0] + len(hit[1]):].strip():
                    break                                                    # what follows says whether a name the client did not declare is a call
                self._text(self.buf[:hit[0]], out)
                self.buf = self.buf[hit[0] + len(hit[1]):]
                self._hit(hit[1], out)
                continue
            keep = 0 if final else partial_suffix(self.buf, marks)
            self._text(self.buf[:len(self.buf) - keep], out)
            self.buf = self.buf[len(self.buf) - keep:]
            break
        if self.ended:
            self.buf = ""
        return out

    def _unclosed(self) -> str:
        """the calls at the end of a reasoning that never closed: declared tools with whole JSON arguments up to the end of the reply; else \"\""""
        for m in re.finditer(r"\[TOOL_CALLS\]([^\[\]\s]+)\[ARGS\]", self.thought):
            at = m.start()
            while (h := _CALL.match(self.thought, at)) and resolve_tool_name(h[1], self.schemas) in self.schemas:
                try:
                    at = json.JSONDecoder().raw_decode(self.thought, h.end())[1]
                except json.JSONDecodeError:
                    break
                if not self.thought[at:].strip():
                    return self.thought[m.start():]
        return ""

    def finish(self) -> list:
        out = self.feed("", final=True)
        if self.mode == "reasoning" and self.parse_tools and (calls := self._unclosed()):
            self.mode = "content"
            out += self.feed(calls, final=True)
        if self.mode in ("name", "args"):
            self._end_call(out)                                             # </s> is not fed: a call is cut only when its arguments are not JSON
        return out


# ------------------------------------------------------------------------------------------------ family
class Mistral5Family(FamilyBase):
    name = "mistral5"
    think_tags = THINK
    force_calls = False
    literal_specials = True                  # the prompt is a _Prompt: "[IMG]" typed in user text is plain text, no marker escaping needed (server/app.py)

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        self.tokenizer, self.defaults, self.vision = tokenizer, defaults or {}, None

    def _effort(self, body: dict) -> tuple:
        """(effort for the prompt, thinking off)"""
        thinking, effort = reasoning_options(body, self.defaults)
        if thinking is False:
            return "low", True
        return effort, False

    def render(self, body: dict) -> Rendered:
        if body.get("continue_final_message") is True:
            raise ChatError("continue_final_message: end the conversation with an assistant message with prefix true; the reply continues it")
        calls = bool(body.get("tools")) and body.get("tool_choice") != "none"
        tools = body.get("tools") or None
        block = (_special("[TOOL_CALLS]"),) if tools and not calls else ()
        tools, name, force = forced_call.forced(tools, body.get("tool_choice"))
        head = ("[TOOL_CALLS]" + (name + "[ARGS]" if name else "")) if force else ""
        (effort, off), msgs, rf = self._effort(body), list(body.get("messages") or []), body.get("response_format")
        images: list | None = [] if self.vision is not None else None
        prompt = render_prompt(msgs, tools, effort, rf, images, forced=(name or "") if force else None)
        cuts = render_cut_texts(lambda ms: render_prompt(ms, tools, effort, rf, [] if images is not None else None, strict=False), msgs, prompt)
        return Rendered(prompt, False, calls, tools, {"reasoning_effort": effort or DEFAULT_EFFORT, "start": head, "hide_reasoning": off}, cut_texts=cuts, images=images or [], block=block,
                        answer=answer_shape(_special("[/THINK]"), _special("[THINK]"), (_special("[TOOL_CALLS]"),) if calls else ()))

    def parser(self, r: Rendered):
        return Mistral5Parser(r.tools, r.parse_tools, start=(r.opts or {}).get("start", ""), hide_reasoning=bool((r.opts or {}).get("hide_reasoning")))
