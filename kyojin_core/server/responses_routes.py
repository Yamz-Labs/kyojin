# SPDX-License-Identifier: MIT
"""OpenAI Responses API (/v1/responses) adapter over Kyojin's unified chat engine: the only wire API of the Codex CLI.

`Request` turns a Responses body (instructions, input items, flat / custom / namespace tools, text.format, reasoning) into the canonical chat
body, `ReplyWriter` turns the reply parser's events into output items and their stream events. The server keeps no response: the client sends the
whole conversation each turn (store is answered false, previous_response_id is refused by name).

Reasoning survives the round trip in `encrypted_content`, which clients replay unchanged even when they drop the plain text: an opaque encoding of
the text, not a secret. Without the reasoning the next prompt differs from what the model wrote and the prefix cache misses."""
from __future__ import annotations

import base64
import binascii
import json
import re
import time
import zlib
from typing import Any

from kyojin_core.chat import ChatError
from kyojin_core.chat.system_turns import system_anywhere

from .check import EFFORT_NAMES

ALIVE_S = 10.0                                            # a stream says something at least this often (Codex's idle timer counts events, not SSE comments)
REASONING_MAX = 1 << 26                                   # bytes one replayed reasoning may unpack to
REASONING_TAG = "kyojin1."                                # head of our encrypted_content; another provider's is not readable here
_ITEM_ID = re.compile(r"(?:rs|msg|fc|ctc)_([0-9a-f]{24})_\d+")      # our item ids name their response: its items go back into one assistant message
_PASS = ("model", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed", "parallel_tool_calls",
         "chat_template_kwargs", "kyojin_flags")
_STATEFUL = {"previous_response_id": "this server keeps no responses: send the whole conversation in input",
             "conversation": "this server keeps no conversations: send the whole conversation in input",
             "prompt": "this server keeps no prompt templates: send the text in instructions or input",
             "background": "this server keeps no responses to poll: use stream"}


# --------------------------------------------------------------------------------------------------------------------- reasoning <-> encrypted_content
def seal(text: str) -> str:
    return REASONING_TAG + base64.b64encode(zlib.compress(text.encode("utf-8", "surrogatepass"))).decode()


def unseal(blob: Any) -> str | None:
    if not isinstance(blob, str) or not blob.startswith(REASONING_TAG):
        return None
    try:
        z = zlib.decompressobj()
        text = z.decompress(base64.b64decode(blob[len(REASONING_TAG):]), REASONING_MAX)
        return text.decode("utf-8", "surrogatepass") if z.eof else None
    except (binascii.Error, zlib.error, UnicodeDecodeError, ValueError):
        return None


def _reasoning_text(item: dict) -> str:
    text = unseal(item.get("encrypted_content"))
    if text is not None:
        return text
    for key in ("content", "summary"):
        parts = item.get(key)
        text = "".join(p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)) if isinstance(parts, list) else ""
        if text:
            return text
    return ""


# --------------------------------------------------------------------------------------------------------------------- request
def _flat(namespace: Any, name: str) -> str:
    """the one name the model sees for a tool of a namespace"""
    return f"{namespace.rstrip('_')}__{name}" if isinstance(namespace, str) and namespace else name


def _content(content: Any, vision: bool, where: str) -> Any:
    """Responses content -> a string, or chat parts when it holds an image the model can see. A part the model cannot take leaves a note in its place:
    it stays in the client's history, so a refusal would end the session for good."""
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        raise ChatError(f"{where} must be a string or an array of parts")
    out = []
    for p in content:
        if isinstance(p, str):
            p = {"type": "input_text", "text": p}
        if not isinstance(p, dict):
            raise ChatError(f"{where} must be a string or an array of parts")
        kind, url = p.get("type"), p.get("image_url")
        if isinstance(p.get("text"), str):
            out.append({"type": "text", "text": p["text"]})
        elif kind == "refusal" and isinstance(p.get("refusal"), str):
            out.append({"type": "text", "text": p["refusal"]})
        elif kind == "input_image" and vision and isinstance(url, str) and url:
            out.append({"type": "image_url", "image_url": {"url": url}})
        else:
            out.append({"type": "text", "text": f"[{kind} omitted: this model cannot read it]"})
    return out if any(p["type"] == "image_url" for p in out) else "".join(p["text"] for p in out)


def _arguments(raw: Any) -> str:
    """a call the client sends back: always a JSON object, a malformed one is kept as text"""
    if isinstance(raw, dict):
        return json.dumps(raw, ensure_ascii=False)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "{}"
    try:
        if isinstance(json.loads(raw), dict):
            return raw
    except (ValueError, TypeError):
        pass
    return json.dumps({"arguments": raw if isinstance(raw, str) else str(raw)}, ensure_ascii=False)


class Request:
    """One /v1/responses body: `chat` is the chat body it stands for, `reply` builds the writer of its answer."""

    def __init__(self, body: dict, app):
        for key, why in _STATEFUL.items():
            if body.get(key):
                raise ChatError(f"{key} is not supported: {why}")
        self.app, self.body = app, body
        self.vision = app.family.vision is not None and not app.vision_off
        self.names: dict[str, tuple] = {}                 # name the model sees -> (kind, namespace, name)
        chat: dict[str, Any] = {k: body[k] for k in _PASS if body.get(k) is not None}
        chat["messages"] = self._messages()
        chat["stream"] = body.get("stream") is True
        if body.get("max_output_tokens") is not None:
            chat["max_tokens"] = body["max_output_tokens"]
        if tools := self._tools():
            chat["tools"] = tools
            if (choice := self._tool_choice(chat)) is not None:
                chat["tool_choice"] = choice
        effort = (body.get("reasoning") or {}).get("effort") if isinstance(body.get("reasoning"), dict) else None
        if isinstance(effort, str) and effort.strip().lower() in EFFORT_NAMES or type(effort) in (int, float):
            chat["reasoning_effort"] = effort             # a level this server does not know yet: the model's default
        fmt = body["text"].get("format") if isinstance(body.get("text"), dict) else None
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            chat["response_format"] = {"type": "json_schema", "json_schema": {k: fmt[k] for k in ("name", "schema", "strict") if fmt.get(k) is not None}}
        elif isinstance(fmt, dict) and fmt.get("type") == "json_object":
            chat["response_format"] = {"type": "json_object"}
        self.chat = chat

    def _messages(self) -> list:
        items = self.body.get("input")
        if isinstance(items, str):
            items = [{"role": "user", "content": items}]
        if not isinstance(items, list) or not items:
            raise ChatError("input must be a non-empty string or array of items")
        ins = self.body.get("instructions")
        if ins is not None and not isinstance(ins, str):
            raise ChatError("instructions must be a string")
        lead, out = [ins] if ins else [], []              # the system text before the first turn: one message, the only place every template takes it
        turn, key = None, None                            # the open assistant message and the response it comes from
        called = set()
        for i, it in enumerate(items):
            where = f"input[{i}]"
            if not isinstance(it, dict):
                raise ChatError(f"{where} must be an object")
            kind = it.get("type") or ("message" if "role" in it else None)
            if kind == "item_reference":
                raise ChatError(f"{where}: item_reference is not supported: this server keeps no items, send the item itself")
            role = it.get("role") if kind == "message" else None
            if kind in ("reasoning", "function_call", "custom_tool_call") or role == "assistant":
                m = _ITEM_ID.fullmatch(it["id"]) if isinstance(it.get("id"), str) else None
                k = m.group(1) if m else None
                if turn is None or k != key or (k is None and self._starts_turn(kind, turn, out)):
                    turn, key = {"role": "assistant", "content": None}, k
                    out.append(turn)
                if kind == "reasoning":
                    if text := _reasoning_text(it):
                        turn["reasoning_content"] = turn.get("reasoning_content", "") + text
                elif kind == "message":
                    text = _content(it.get("content"), False, f"{where}.content")
                    turn["content"] = (turn["content"] or "") + text
                else:
                    if not isinstance(it.get("name"), str) or not it["name"]:
                        raise ChatError(f"{where}.name must be a non-empty string")
                    args = _arguments(it.get("arguments")) if kind == "function_call" else json.dumps({"input": str(it.get("input") or "")}, ensure_ascii=False)
                    called.add(it.get("call_id"))
                    turn.setdefault("tool_calls", []).append({"id": str(it.get("call_id") or ""), "type": "function",
                                                              "function": {"name": _flat(it.get("namespace"), it["name"]), "arguments": args}})
            elif kind in ("function_call_output", "custom_tool_call_output"):
                got = it.get("output")
                text = _content(got if isinstance(got, (str, list)) or got is None else json.dumps(got, ensure_ascii=False), self.vision, f"{where}.output")
                if it.get("call_id") in called:
                    out.append({"role": "tool", "tool_call_id": str(it["call_id"]), "content": text})
                else:                                     # its call is of a kind this server left out: the result is still worth reading
                    out.append({"role": "user", "content": text})
                    turn = None
            elif role in ("system", "developer"):
                text = _content(it.get("content"), False, f"{where}.content")
                if not out:
                    lead.append(text)
                elif text:
                    out.append({"role": "system" if system_anywhere(self.app.family) else "user", "content": text})
                    turn = None
            elif role == "user" or (role is None and it.get("content")):            # or an item type of a later client that carries text
                out.append({"role": "user", "content": _content(it.get("content"), self.vision, f"{where}.content")})
                turn = None
            elif role is not None:
                raise ChatError(f"{where}.role {role!r} is not a role this server knows (user, assistant, system, developer)")
        for m in out:                                     # the shape the chat route's own reply has
            if m["role"] == "assistant" and m["content"] is None and not m.get("tool_calls"):
                m["content"] = ""
        lead = [t for t in lead if t]
        return ([{"role": "system", "content": "\n\n".join(lead)}] if lead else []) + out

    @staticmethod
    def _starts_turn(kind: str, turn: dict, out: list) -> bool:
        """an item without one of our ids: does it open a new assistant message?"""
        if out[-1] is not turn:                           # a tool result came in between
            return True
        said = turn["content"] is not None or "tool_calls" in turn
        return said and kind == "reasoning" or turn["content"] is not None and kind == "message"

    def _tools(self) -> list:
        tools, out = self.body.get("tools"), []
        if tools is None:
            return out
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            raise ChatError("tools must be an array of objects")

        def add(t: dict, ns: str | None, about: str):
            kind = t.get("type")
            if kind not in ("function", "custom"):        # a hosted tool (web_search, ...): nothing here can run it, so the model does not hear of it
                return False
            if not isinstance(t.get("name"), str) or not t["name"]:
                raise ChatError(f"tools: a {kind} tool needs a name")
            about, params = (about + "\n" if about else "") + (t.get("description") or ""), t.get("parameters")
            if kind == "custom":
                fmt = t.get("format") if isinstance(t.get("format"), dict) else {}
                if fmt.get("definition"):
                    about += f"\n\nThe text must match this {fmt.get('syntax') or ''} grammar:\n{fmt['definition']}"
                about += "\n\nCall it with one argument, `input`: the whole raw text."
                params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw text"}}, "required": ["input"]}
            name = _flat(ns, t["name"])
            self.names[name] = (kind, ns, t["name"])
            out.append({"type": "function", "function": {"name": name, "description": about, "parameters": params or {"type": "object", "properties": {}}}})
            return True
        for t in tools:
            if t.get("type") == "namespace" and isinstance(t.get("tools"), list):
                about = t.get("description") or ""        # said once, on its first tool
                for sub in t["tools"]:
                    if isinstance(sub, dict) and add(sub, t.get("name"), about):
                        about = ""
            else:
                add(t, None, "")
        for name, (kind, ns, bare) in list(self.names.items()):      # a model that leaves the namespace out still reaches the tool
            self.names.setdefault(bare, (kind, ns, bare))
        return out

    def _tool_choice(self, chat: dict) -> Any:
        tc = self.body.get("tool_choice")
        if not isinstance(tc, dict):
            return tc
        seen = {t["function"]["name"] for t in chat["tools"]}

        def named(c: Any) -> str | None:
            if not isinstance(c, dict) or c.get("type") not in ("function", "custom") or not isinstance(c.get("name"), str):
                return None
            name = _flat(c.get("namespace"), c["name"])
            if name not in seen:
                raise ChatError(f"tool_choice names {name!r}, which is not in tools")
            return name
        if tc.get("type") == "allowed_tools":
            keep = {named(c) for c in tc.get("tools") or []} - {None}
            chat["tools"] = [t for t in chat["tools"] if t["function"]["name"] in keep]
            if not chat["tools"]:
                del chat["tools"]
                return None
            return "required" if tc.get("mode") == "required" else "auto"
        name = named(tc)
        return "auto" if name is None else {"type": "function", "function": {"name": name}}      # None: a hosted tool, not offered

    def reply(self, send, rid: str, created: int, cut) -> "ReplyWriter":
        """send(event name, object), None for a plain reply; cut() -> the parser stopped inside a tool call"""
        return ReplyWriter(self, send, rid, created, cut)


# --------------------------------------------------------------------------------------------------------------------- reply
def _custom_input(args: str) -> str:
    """the raw text of a freeform call: its `input` argument, or the only string the model gave under another name"""
    try:
        got = json.loads(args)
    except ValueError:
        return args
    if isinstance(got, dict):
        if isinstance(got.get("input"), str):
            return got["input"]
        texts = [v for v in got.values() if isinstance(v, str)]
        if len(texts) == 1:
            return texts[0]
    return args


class ReplyWriter:
    """Parser events in, output items out: each step is a stream event and the finished items make the response object, so that a streamed and a
    plain reply are the same thing. An open item is closed by the next one or by finish()."""

    def __init__(self, req: Request, send, rid: str, created: int, cut):
        self.req, self._out, self._cut = req, send, cut
        self.key = rid.rpartition("-")[2]
        self.seq, self.at = 0, time.perf_counter()
        self.items: list[dict] = []
        self.open: dict | None = None                     # the item being written, always the last one
        self.text: list[str] = []                         # its text / arguments so far
        self.calls: dict[int, dict] = {}                  # parser index -> call item (one that is no longer open takes no more text)
        b = req.body
        text = b.get("text") if isinstance(b.get("text"), dict) else {}
        self.head = {"id": f"resp_{self.key}", "object": "response", "created_at": created, "status": "in_progress", "background": False, "error": None,
                     "incomplete_details": None, "instructions": None, "max_output_tokens": b.get("max_output_tokens"), "model": req.app.model_id,
                     "output": [], "parallel_tool_calls": b.get("parallel_tool_calls") is not False, "previous_response_id": None,
                     "reasoning": {"effort": req.chat.get("reasoning_effort"), "summary": None}, "store": False, "temperature": b.get("temperature"),
                     "text": {"format": text.get("format") or {"type": "text"}}, "tool_choice": b.get("tool_choice") or "auto",
                     "tools": [], "top_p": b.get("top_p"), "truncation": "disabled", "usage": None,       # instructions and tools are not echoed: tens of KB, three times
                     "metadata": b.get("metadata") if isinstance(b.get("metadata"), dict) else {}}
        self._response("created")
        self._response("in_progress")

    def _send(self, kind: str, **fields):
        if self._out is not None:
            self._out(kind, {"type": kind, "sequence_number": self.seq, **fields})
        self.seq += 1
        self.at = time.perf_counter()

    def _response(self, step: str):
        self._send(f"response.{step}", response=self.head)

    def _at(self, item: dict, **more) -> dict:
        return {"item_id": item["id"], "output_index": len(self.items) - 1, **more}

    def alive(self):
        """a long prefill, or call text the parser holds back: repeat response.in_progress, which every client knows"""
        if time.perf_counter() - self.at >= ALIVE_S:
            self._response("in_progress")

    # ---------------------------------------------------------------- items
    def _start(self, prefix: str, item: dict):
        self._close()
        self.open, self.text = {"id": f"{prefix}_{self.key}_{len(self.items)}", **item, "status": "in_progress"}, []
        self.items.append(self.open)
        self._send("response.output_item.added", output_index=len(self.items) - 1, item=dict(self.open))

    @staticmethod
    def _part(item: dict, text: str) -> dict:
        return {"type": "reasoning_text", "text": text} if item["type"] == "reasoning" else \
            {"type": "output_text", "text": text, "annotations": [], "logprobs": []}

    def _close(self, status: str = "completed"):
        it, text = self.open, "".join(self.text)
        if it is None:
            return
        self.open = None
        kind = it["type"]
        if kind in ("reasoning", "message"):
            part, ev = self._part(it, text), "reasoning_text" if kind == "reasoning" else "output_text"
            self._send(f"response.{ev}.done", **self._at(it, content_index=0, text=text, **({} if kind == "reasoning" else {"logprobs": []})))
            self._send("response.content_part.done", **self._at(it, content_index=0, part=part))
            it["content"] = [part]
            if kind == "reasoning":
                it["encrypted_content"] = seal(text)
        elif kind == "custom_tool_call":
            it["input"] = _custom_input(text)
            if status == "completed":
                self._send("response.custom_tool_call_input.delta", **self._at(it, delta=it["input"]))
                self._send("response.custom_tool_call_input.done", **self._at(it, input=it["input"]))
        else:
            it["arguments"] = text or "{}"
            if status == "completed":
                self._send("response.function_call_arguments.done", **self._at(it, arguments=it["arguments"]))
        it["status"] = status
        if status == "completed" or kind in ("reasoning", "message"):       # a call cut short gets no done event: Codex would run half a command
            self._send("response.output_item.done", output_index=len(self.items) - 1, item=it)

    def on_event(self, ev: tuple):
        kind = ev[0]
        if kind in ("reasoning", "content"):
            want = "reasoning" if kind == "reasoning" else "message"
            if self.open is None or self.open["type"] != want:
                self._start(*(("rs", {"type": "reasoning", "summary": [], "content": []}) if want == "reasoning" else
                              ("msg", {"type": "message", "role": "assistant", "content": []})))
                self._send("response.content_part.added", **self._at(self.open, content_index=0, part=self._part(self.open, "")))
            self.text.append(ev[1])
            if want == "reasoning":
                self._send("response.reasoning_text.delta", **self._at(self.open, content_index=0, delta=ev[1]))
            else:
                self._send("response.output_text.delta", **self._at(self.open, content_index=0, delta=ev[1], logprobs=[]))
        elif kind == "tool_start":
            name = ev[3] if ev[4] is None else _flat(ev[4], ev[3])
            how, ns, bare = self.req.names.get(name) or ("function", ev[4], ev[3])
            item = {"type": "custom_tool_call", "call_id": ev[2], "name": bare, "input": ""} if how == "custom" else \
                {"type": "function_call", "call_id": ev[2], "name": bare, "arguments": ""}
            if ns:
                item["namespace"] = ns
            self._start("ctc" if how == "custom" else "fc", item)
            self.calls[ev[1]] = self.open
        elif kind == "tool_args":
            if self.open is not None and self.calls.get(ev[1]) is self.open:
                self.text.append(ev[2])
                if self.open["type"] == "function_call":
                    self._send("response.function_call_arguments.delta", **self._at(self.open, delta=ev[2]))
        elif kind == "tool_end":
            if self.open is not None and self.calls.get(ev[1]) is self.open and not self._cut():
                self._close()

    # ---------------------------------------------------------------- end of the reply
    def finish(self, stats: dict, n_comp: int, finish: str) -> dict:
        cut = finish == "length"
        if not self.items:                                # an empty reply is an empty message, not nothing
            self.on_event(("content", ""))
        self._close("incomplete" if cut else "completed")
        prompt = int(stats.get("prompt_tokens") or 0)
        thought = "".join(p["text"] for it in self.items if it["type"] == "reasoning" for p in it["content"])
        self.head = {**self.head, "status": "incomplete" if cut else "completed", "incomplete_details": {"reason": "max_output_tokens"} if cut else None,
                     "output": self.items,
                     "usage": {"input_tokens": prompt, "input_tokens_details": {"cached_tokens": min(int(stats.get("cached_tokens") or 0), prompt), "cache_write_tokens": 0},
                               "output_tokens": int(n_comp), "output_tokens_details": {"reasoning_tokens": min(len(self.req.app.encode(thought)), int(n_comp)) if thought else 0},
                               "total_tokens": prompt + int(n_comp)}}
        self._response(self.head["status"])
        return self.head

    def fail(self, message: str, code: str = "server_error"):
        """the stream is open: an error ends it as response.failed"""
        self.head = {**self.head, "status": "failed", "error": {"code": code, "message": message}, "output": [it for it in self.items if it is not self.open]}
        self._response("failed")
