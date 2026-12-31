# SPDX-License-Identifier: MIT
"""Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) adapter over Kyojin's unified chat engine.

Translates Anthropic request bodies (system, content blocks, cache_control, tools, tool_use, tool_result, thinking, base64 images, documents) into
Kyojin's canonical chat request so RAM/SSD prefix caching, speculative decoding, vision, and continuous batching work identically with zero duplication.

What an agent client relies on:
  - a system message in the middle of the conversation goes into the turn it follows, inside <system-reminder> tags: most chat templates refuse one that is
    not first, and a turn of its own could change how the template renders the turns before it;
  - a tool with defer_loading stays out of the prompt until a tool_result refers to it (tool_reference); its schema is then written in that tool result. The
    tools block at the head never changes, so each prompt continues the one before and the prefix cache holds;
  - what the model cannot read (an image without a vision tower, a PDF) becomes one line that says so; fields and blocks this server does not know are
    skipped or named the same way, never a refusal."""
from __future__ import annotations

import base64
import json
import time
from typing import Any

from kyojin_core.chat import ChatError
from kyojin_core.chat.family_base import ask
from kyojin_core.chat.reasoning import LEVELS, fit_effort
from kyojin_core.chat.system_turns import add_system, append_text


class LateTools(list):
    """chat body key `late_tools`: the deferred tools, for the reply parser only (App.render). A type no JSON body can hold."""


# ------------------------------------------------------------------------------------------------ content blocks
CLIENT_TOOLS = ("bash_", "text_editor_", "computer_", "memory_")         # typed tools without a schema that the client runs; any other typed tool is run by the API, not here
SEARCH_TOOL = "tool_search_tool_"
LOADED = "Loaded tools, called from now on like the tools listed at the start:"


def _note(text: str) -> dict:
    return {"type": "text", "text": f"[{text}]", "line": True}


def _image(src: Any, sees: bool) -> dict:
    if not sees:
        return _note("image omitted: this server cannot show images to the model")
    src = src if isinstance(src, dict) else {}
    url = f"data:{src.get('media_type') or 'image/png'};base64,{src['data']}" if src.get("type") == "base64" and src.get("data") else src.get("url")
    if not isinstance(url, str) or not url.startswith("data:"):
        return _note("image omitted: it is not in the request, this server fetches no URL or file")
    return {"type": "image_url", "image_url": {"url": url}}


def _document(blk: dict, sees: bool) -> list:
    src = blk.get("source") if isinstance(blk.get("source"), dict) else {}
    kind, mime, data = src.get("type"), str(src.get("media_type") or ""), src.get("data")
    title = str(blk.get("title") or "").strip()
    name = [{"type": "text", "text": f"Document {title}:", "line": True}] if title else []
    if kind == "content":
        return name + _parts(src.get("content"), sees)
    if kind == "base64" and isinstance(data, str) and (mime.startswith("text/") or mime == "application/json"):
        try:
            kind, data = "text", base64.b64decode(data).decode("utf-8")
        except ValueError:
            pass
    if kind == "text" and isinstance(data, str):
        return name + [{"type": "text", "text": data, "line": True}]
    return [_note(f"document{' ' + title if title else ''}{' (' + mime + ')' if mime else ''} omitted: this server reads plain text and images only")]


def _schemas(names: list, tools: dict) -> list:
    """the text of consecutive tool_reference blocks: the schemas, in the form agent clients announce for them"""
    out = []
    known = [tools[n] for n in names if n in tools]
    if known:
        rows = "\n".join(f"<function>{json.dumps(fn, ensure_ascii=False)}</function>" for fn in known)
        out.append({"type": "text", "text": f"{LOADED}\n<functions>\n{rows}\n</functions>", "line": True})
    return out + [_note(f"tool {n} omitted: the request has no schema for it") for n in names if n not in tools]


def _parts(content: Any, sees: bool, tools: dict | None = None) -> list:
    """content (string, block or list of blocks) -> text and image_url parts; "line": the text stands on lines of its own"""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    out: list = []
    refs: list = []
    for blk in content if isinstance(content, list) else [content]:
        kind = blk.get("type") if isinstance(blk, dict) else None
        if kind == "tool_reference":
            refs.append(str(blk.get("tool_name") or ""))
            continue
        if refs:
            out, refs = out + _schemas(refs, tools or {}), []
        if isinstance(blk, str):
            out.append({"type": "text", "text": blk})
        elif not isinstance(blk, dict):
            continue
        elif kind == "text":
            out.append({"type": "text", "text": str(blk.get("text") or "")})
        elif kind == "image":
            out.append(_image(blk.get("source"), sees))
        elif kind == "document":
            out += _document(blk, sees)
        else:                                                          # search_result, or a block of a later version: its text, else its name
            head = " ".join(str(blk[k]) for k in ("title", "source") if isinstance(blk.get(k), str))
            inner = _parts(blk["text"] if isinstance(blk.get("text"), str) else blk.get("content"), sees, tools)
            out += [{"type": "text", "text": head, "line": True}] if head and inner else []
            out += [{**p, "line": True} if p["type"] == "text" else p for p in inner] or [_note(f"{kind} block omitted: this server cannot read it")]
    return out + _schemas(refs, tools or {})


def _content(parts: list) -> Any:
    """parts -> one string, or a part list when there is an image in it"""
    out: list = []
    line = False
    for p in parts:
        if p["type"] != "text":
            out.append(p)
            continue
        own = p.get("line", False)
        if out and out[-1]["type"] == "text":
            sep = "\n" if (own or line) and out[-1]["text"] and not out[-1]["text"].endswith("\n") else ""
            out[-1]["text"] += sep + p["text"]
        else:
            out.append({"type": "text", "text": p["text"]})
        line = own
    if any(p["type"] != "text" for p in out):
        return out
    return out[0]["text"] if out else ""


UNREADABLE = "image omitted: the server cannot read it (damaged, of an unknown format or shape, too large, or not in the request itself)"


def without_unreadable(messages: list, plan, refuse_last: bool) -> list:
    """chat messages for a model that sees: an image no tower could take becomes a note. It stays in the client's history (a truncated PNG a tool read), so a refusal
    would come back on every later turn. refuse_last: not in a last message of the user, who gets the error once. The text never varies: the prefix cache reads it."""
    from ..chat.ds41_render import ChatFormatError, _image_record
    from ..vision.base import VisionError

    def bad(p: dict) -> bool:
        try:
            plan(_image_record(p))
        except (VisionError, ChatFormatError):
            return True
        return False
    n = len(messages) - (1 if refuse_last and isinstance(messages[-1], dict) and messages[-1].get("role") == "user" else 0)
    return without_images(messages[:n], bad, UNREADABLE) + messages[n:]


def without_images(messages: list, which=lambda p: True, note: str = "image omitted: this server cannot show images to the model") -> list:
    """chat messages for a model that reads text only: each image part (that `which` picks) becomes the note /v1/messages writes, on a line of its own"""
    from ..chat.ds41_render import IMAGE_PART_TYPES
    picked: dict = {}

    def is_image(p: Any) -> bool:
        if not isinstance(p, dict) or p.get("type") not in IMAGE_PART_TYPES:
            return False
        if id(p) not in picked:
            picked[id(p)] = which(p)
        return picked[id(p)]

    def text(p: Any) -> Any:
        if isinstance(p, str):
            return {"type": "text", "text": p}
        if is_image(p):
            return _note(note)
        return {"type": "text", "text": p["text"]} if isinstance(p, dict) and p.get("type") in ("text", "input_text") else p
    return [{**m, "content": _content([text(p) for p in m["content"]])} if isinstance(m, dict) and isinstance(m.get("content"), list) and any(map(is_image, m["content"])) else m
            for m in messages]


# ------------------------------------------------------------------------------------------------ what the loaded model takes (chat/family_base.ask)
def _sees(app) -> bool:
    v = app.family.vision
    return v is not None and v.available() and not app.vision_off


def _tool_images(family) -> bool:
    """the template writes the placeholder of an image that sits in a tool result, as it does for one of the user"""
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    call = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}]

    def grows(role: str, before: list) -> int:
        sizes = [len(family.render({"messages": [*before, {"role": role, "tool_call_id": "c0", "content": [{"type": "text", "text": "x"}, *imgs]}]}).prompt) for imgs in ([img], [img, img])]
        return sizes[1] - sizes[0]
    try:
        return grows("tool", call) == grows("user", []) > 0
    except Exception:                                                  # noqa: BLE001  (the template refuses it)
        return False


SIGNATURE = "kyojin"                                       # thinking blocks carry one: a client may drop unsigned thinking from the next request; never checked here


def _effort(body: dict, app) -> str | None:
    """output_config.effort, else the thinking budget; None (adaptive thinking, a level this server does not know) = the server's own default"""
    thinking = body.get("thinking") if isinstance(body.get("thinking"), dict) else {}
    if thinking.get("type") == "disabled":
        return "none"
    level = body["output_config"].get("effort") if isinstance(body.get("output_config"), dict) else None
    level = level.strip().lower() if isinstance(level, str) else None
    if level not in LEVELS:
        if thinking.get("type") != "enabled":
            return None
        budget = thinking.get("budget_tokens")
        budget = budget if isinstance(budget, (int, float)) else 0
        level = "high" if budget >= 8192 else ("medium" if budget >= 2048 else "low")
    return level if app is None else fit_effort(app.family, level)


def _strip_billing_system(raw: Any) -> Any:
    """Drop Anthropic client billing-header blocks (e.g. Claude Code's per-session `x-anthropic-billing-header:`) so conversations share their system prefix."""
    if isinstance(raw, list):
        return [b for b in raw if not (isinstance(b, dict) and b.get("type") == "text"
                                       and str(b.get("text") or "").lstrip().startswith("x-anthropic-billing-header:"))]
    if isinstance(raw, str) and raw.lstrip().startswith("x-anthropic-billing-header:"):
        lines = raw.splitlines()
        return "\n".join(lines[1:]).lstrip("\n")
    return raw


# ------------------------------------------------------------------------------------------------ messages
def _convert_messages(body: dict, tools: dict, app=None) -> list[dict]:
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ChatError("messages must be a non-empty list")
    sees = app is None or _sees(app)
    top = _content(_parts(_strip_billing_system(body.get("system")), False))
    out: list[dict] = [{"role": "system", "content": top}] if top else []
    held: list[str] = []                                               # reminders that follow an assistant turn: they open the next user turn

    def flush():
        if held:
            out.append({"role": "user", "content": "\n\n".join(held)})
            held.clear()

    for m in raw_msgs:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system"):
            raise ChatError("each message must have role 'user', 'assistant' or 'system'")
        role, content = m["role"], m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            raise ChatError("message content must be a string or a list of content blocks")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else [b for b in content or [] if isinstance(b, (dict, str))]
        kinds = [b.get("type") if isinstance(b, dict) else "text" for b in blocks]

        if role == "system":
            text = _content(_parts(blocks, False, tools))
            if text:
                add_system(out, held, text)
        elif role == "user":
            results, moved = [], []
            for b in (b for b, k in zip(blocks, kinds) if k == "tool_result"):
                parts = _parts(b.get("content"), sees, tools)
                if b.get("is_error") is True:                          # no chat template has a field for it; a result without the flag stays as it was (prefix cache)
                    parts.insert(0, _note("tool error"))
                if app is not None and any(p["type"] != "text" for p in parts) and not ask(app.family, "tool images", lambda: _tool_images(app.family)):
                    moved += [p for p in parts if p["type"] != "text"]
                    parts = [p if p["type"] == "text" else _note("image: at the start of the next user message") for p in parts]
                results.append({"role": "tool", "tool_call_id": str(b.get("tool_use_id") or ""), "content": _content(parts)})
            parts = moved + _parts([b for b, k in zip(blocks, kinds) if k != "tool_result"], sees, tools)
            if results and held:
                append_text(results[-1], "\n\n".join(held))
                held.clear()
            out.extend(results)
            if held:
                parts = [{"type": "text", "text": "\n\n".join(held) + ("\n\n" if parts else "")}, *parts]
                held.clear()
            if parts or not results:
                out.append({"role": "user", "content": _content(parts)})
        else:
            flush()
            calls = []
            for b in (b for b, k in zip(blocks, kinds) if k == "tool_use"):
                inp = b.get("input")
                args = inp if isinstance(inp, str) else json.dumps(inp if inp is not None else {}, ensure_ascii=False)
                calls.append({"id": str(b.get("id") or f"toolu_{len(calls)}"), "type": "function", "function": {"name": str(b.get("name") or ""), "arguments": args}})
            said = "".join(b if isinstance(b, str) else b["text"] for b in blocks if isinstance(b, str) or isinstance(b.get("text"), str))
            msg: dict[str, Any] = {"role": "assistant", "content": said if (said or not calls) else None}
            thought = "".join(str(b.get("thinking") or "") for b, k in zip(blocks, kinds) if k == "thinking")
            if thought:
                msg["reasoning_content"] = thought
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    flush()
    plan = getattr(app.family.vision, "plan", None) if app is not None and sees else None
    return without_unreadable(out, plan, refuse_last=False) if plan else out


# ------------------------------------------------------------------------------------------------ tools
def _convert_tools(body: dict) -> tuple[list, list, dict]:
    """(tools of the prompt's tools block, deferred tools, name -> schema of all of them)"""
    raw = body.get("tools")
    if raw is None:
        return [], [], {}
    if not isinstance(raw, list):
        raise ChatError("tools must be a list")
    choice = body.get("tool_choice")
    forced = choice.get("name") if isinstance(choice, dict) and choice.get("type") == "tool" else None
    head, late, by_name = [], [], {}
    unloadable = any(isinstance(t, dict) and str(t.get("type") or "").startswith(SEARCH_TOOL) for t in raw)      # a tool search only the API runs
    for t in raw:
        kind = t.get("type") if isinstance(t, dict) else None
        if kind not in (None, "custom") and "input_schema" not in t and not str(kind).startswith(CLIENT_TOOLS):
            continue                                                   # web_search, code_execution, mcp_toolset ...: nothing here can run it
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"]:
            raise ChatError("each tool must have a name")
        fn: dict[str, Any] = {"name": t["name"]}
        if "description" in t:
            fn["description"] = t["description"]
        if "input_schema" in t:
            fn["parameters"] = t["input_schema"]
        by_name[t["name"]] = fn
        wait = t.get("defer_loading") is True and not unloadable and t["name"] != forced
        (late if wait else head).append({"type": "function", "function": fn})
    return (head, late, by_name) if head else (late, [], by_name)      # only deferred tools: nothing could load them


def _convert_tool_choice(tc: Any, names: set) -> Any:
    """None (the model decides) for a choice this server does not know or that no tool can meet"""
    kind = tc.get("type") if isinstance(tc, dict) else tc
    if kind in ("auto", "none"):
        return kind
    if kind in ("any", "required"):
        return "required" if names else None
    if kind == "tool" and isinstance(tc, dict) and tc.get("name") in names:
        return {"type": "function", "function": {"name": tc["name"]}}
    return None


def _response_format(body: dict) -> dict | None:
    """output_config.format (structured output) as the chat route's response_format; a format this server cannot enforce is refused"""
    config = body.get("output_config")
    fmt = config.get("format") if isinstance(config, dict) else None
    if fmt is None:
        return None
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema" or not isinstance(fmt.get("schema"), dict):
        raise ChatError('output_config.format must be {"type": "json_schema", "schema": {...}}')
    return {"type": "json_schema", "json_schema": {"name": "response", "schema": fmt["schema"]}}


def chat_body(body: dict, app=None) -> dict:
    """An Anthropic /v1/messages payload -> Kyojin's internal chat body. `app` (server/app.py) says what the loaded model takes: images, effort levels."""
    if not isinstance(body, dict):
        raise ChatError("request body must be a JSON object")
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ChatError("max_tokens must be a positive integer")
    head, late, by_name = _convert_tools(body)
    out: dict[str, Any] = {"messages": _convert_messages(body, by_name, app), "max_tokens": max_tokens, "stream": body.get("stream") is True}
    if "model" in body:
        out["model"] = body["model"]
    for k in ("temperature", "top_p", "top_k"):
        if k in body and body[k] is not None:
            out[k] = body[k]
    if "stop_sequences" in body and body["stop_sequences"] is not None:
        out["stop"] = body["stop_sequences"]
    if head:
        out["tools"] = head
    if late:
        out["late_tools"] = LateTools(late)
    if (tc := _convert_tool_choice(body.get("tool_choice"), {t["function"]["name"] for t in head})) is not None:
        out["tool_choice"] = tc
    if (effort := _effort(body, app)) is not None:
        out["reasoning_effort"] = effort
    if (fmt := _response_format(body)) is not None:
        out["response_format"] = fmt
    return out


def count_tokens(app, body: dict) -> dict:
    """/v1/messages/count_tokens: the prompt a real request would read, tokenized; the engine is not asked"""
    from .check import check_request
    chat = chat_body({**body, "max_tokens": 1}, app)
    check_request(chat, True)
    return {"input_tokens": len(app.encode_chat(app.render(chat, resume=True))[0])}


def stop_reason_of(finish: str, stop_word: str | None = None) -> str:
    if finish == "tool_calls":
        return "tool_use"
    if finish == "length":
        return "max_tokens"
    if stop_word is not None:
        return "stop_sequence"
    return "end_turn"


def usage_of(stats: dict, n_comp: int) -> dict:
    cached = int(stats.get("cached_tokens") or 0)
    prompt = int(stats.get("prompt_tokens") or 0)
    return {
        "input_tokens": max(0, prompt - cached),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
        "output_tokens": int(n_comp),
    }


def final_message(rid: str, model: str, msg: dict, stats: dict, n_comp: int, finish: str, stop_word: str | None = None) -> dict:
    blocks: list[dict] = []
    if msg["reasoning"]:
        blocks.append({"type": "thinking", "thinking": "".join(msg["reasoning"]), "signature": SIGNATURE})
    text = "".join(msg["content"])
    if text or (not msg["calls"] and not blocks):
        blocks.append({"type": "text", "text": text})
    for c in msg["calls"]:
        raw_args = (c.get("function") or {}).get("arguments") or "{}"
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            if finish == "length":                            # cut inside its arguments: not a call to run
                continue
            parsed = {"_raw": raw_args}
        blocks.append({
            "type": "tool_use",
            "id": c.get("id") or "toolu_0",
            "name": (c.get("function") or {}).get("name") or "",
            "input": parsed if isinstance(parsed, dict) else {"value": parsed},
        })
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return {
        "id": rid,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason_of(finish, stop_word),
        "stop_sequence": stop_word,
        "usage": usage_of(stats, n_comp),
    }


ALIVE_S = 10.0                                            # a stream that decodes text the parser holds back says something at least this often


class AnthropicStream:
    """Stateful SSE event generator for Anthropic /v1/messages streaming."""

    def __init__(self, send_ev, rid: str, model: str, prompt_tokens: int):
        self._send_ev, self._at = send_ev, 0.0
        self._rid = rid
        self._model = model
        self._idx = -1
        self._open_kind: str | None = None
        self._tool_block_idx: dict[int, int] = {}
        self._send("message_start", {
            "type": "message_start",
            "message": {
                "id": rid,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": int(prompt_tokens), "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0},
            },
        })

    def _send(self, kind: str, data: dict):
        self._send_ev(kind, data)
        self._at = time.perf_counter()

    def alive(self):
        if time.perf_counter() - self._at >= ALIVE_S:
            self._send("ping", {"type": "ping"})

    def _close_open(self):
        if self._open_kind is not None:
            if self._open_kind == "thinking":
                self._send("content_block_delta", {"type": "content_block_delta", "index": self._idx, "delta": {"type": "signature_delta", "signature": SIGNATURE}})
            self._send("content_block_stop", {"type": "content_block_stop", "index": self._idx})
            self._open_kind = None

    def on_event(self, ev: tuple):
        kind = ev[0]
        if kind == "reasoning":
            if self._open_kind != "thinking":
                self._close_open()
                self._idx += 1
                self._open_kind = "thinking"
                self._send("content_block_start", {"type": "content_block_start", "index": self._idx, "content_block": {"type": "thinking", "thinking": ""}})
            self._send("content_block_delta", {"type": "content_block_delta", "index": self._idx, "delta": {"type": "thinking_delta", "thinking": ev[1]}})
        elif kind == "content":
            if self._open_kind != "text":
                self._close_open()
                self._idx += 1
                self._open_kind = "text"
                self._send("content_block_start", {"type": "content_block_start", "index": self._idx, "content_block": {"type": "text", "text": ""}})
            self._send("content_block_delta", {"type": "content_block_delta", "index": self._idx, "delta": {"type": "text_delta", "text": ev[1]}})
        elif kind == "tool_start":
            self._close_open()
            self._idx += 1
            self._open_kind = "tool_use"
            self._tool_block_idx[ev[1]] = self._idx
            self._send("content_block_start", {
                "type": "content_block_start",
                "index": self._idx,
                "content_block": {"type": "tool_use", "id": ev[2], "name": ev[3], "input": {}},
            })
        elif kind == "tool_args":
            bidx = self._tool_block_idx.get(ev[1], self._idx)
            self._send("content_block_delta", {"type": "content_block_delta", "index": bidx, "delta": {"type": "input_json_delta", "partial_json": ev[2]}})

    def finish(self, stats: dict, n_comp: int, finish: str, stop_word: str | None = None):
        self._close_open()
        self._send("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason_of(finish, stop_word), "stop_sequence": stop_word},
            "usage": usage_of(stats, n_comp),
        })
        self._send("message_stop", {"type": "message_stop"})
