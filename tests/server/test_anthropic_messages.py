# SPDX-License-Identifier: MIT
"""Unit & HTTP tests for Anthropic Messages API (/v1/messages) adapter."""
from __future__ import annotations

import json
import queue
import threading
import urllib.request

import pytest

from kyojin_core.chat import ChatError
from kyojin_core.server import anthropic_routes
from kyojin_core.server.http import make_server
from kyojin_core.server.metrics import Metrics


def test_chat_body_system_cache_control_tools_and_thinking():
    req = {
        "model": "ds41",
        "max_tokens": 256,
        "system": [
            {"type": "text", "text": "You are concise.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": " Use tools."},
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "check tool"},
                {"type": "tool_use", "id": "toolu_1", "name": "ping", "input": {"host": "a"}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"},
                {"type": "text", "text": "Now reply"},
            ]},
        ],
        "tools": [{"name": "ping", "description": "Ping host", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto"},
        "thinking": {"type": "enabled", "budget_tokens": 4096},
        "stop_sequences": ["DONE"],
    }
    out = anthropic_routes.chat_body(req)
    assert out["max_tokens"] == 256
    assert out["stop"] == ["DONE"]
    assert out["reasoning_effort"] == "medium"
    assert out["tool_choice"] == "auto"
    assert out["tools"][0]["function"]["name"] == "ping"
    assert out["messages"][0] == {"role": "system", "content": "You are concise. Use tools."}
    assert out["messages"][2]["tool_calls"][0]["id"] == "toolu_1"
    assert out["messages"][3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "ok"}
    assert out["messages"][4] == {"role": "user", "content": "Now reply"}


def test_chat_body_requires_positive_max_tokens():
    with pytest.raises(ChatError):
        anthropic_routes.chat_body({"messages": [{"role": "user", "content": "hi"}]})


def test_http_v1_messages_sync_and_stream(monkeypatch):
    from kyojin_core.chat.events import ParserBase
    from kyojin_core.chat.family_base import FamilyBase
    from kyojin_core.server.engine_hooks import EngineHooks
    monkeypatch.setattr("kyojin_core.server.http.PEND_MAX", 1)     # this parser reads one token a piece: no batch of queued tokens
    class _Handle:
        def __init__(self, toks):
            self.events = queue.Queue()
            self.cancelled = threading.Event()
            for t in toks:
                self.events.put(("tok", t))
            self.events.put(("done", "stop", {
                "prompt_tokens": 20, "cached_tokens": 12, "completion_tokens": len(toks),
                "queue_s": 0.0, "ttft_s": 0.01, "total_s": 0.05, "prefill_s": 0.01, "decode_s": 0.04,
            }))
        def cancel(self):
            self.cancelled.set()

    class _Parser(ParserBase):
        def feed(self, piece):
            if piece == "THINK:":
                return [("reasoning", "hmm")]
            if piece == "TOOL":
                return [("tool_start", 0, "toolu_abc", "read_file", None), ("tool_args", 0, '{"path":"a.py"}')]
            return [("content", piece)]
        def finish(self):
            return []

    class _Family(FamilyBase):
        name = "test"
        def parser(self, rendered):
            return _Parser()

    class _Tok:
        def __init__(self):
            self.vocab = {1: "THINK:", 2: "Hello", 3: " world", 4: "TOOL"}
        def decode(self, ids, skip_special_tokens=False):
            return "".join(self.vocab.get(i, "") for i in ids)

    class _Engine(EngineHooks):
        ctx = 32768
        def __init__(self, seq):
            self._seq = seq
        def status(self):
            return {"device": "cpu", "ctx": 32768, "native": True}
        def submit(self, ids, **kw):
            return _Handle(self._seq)

    class _App:
        model_id = "kyojin-test"
        owned_by = "kyojin"
        t0 = 0.0
        stop_ids = ()
        count = 0
        draining = False
        identity = None
        chat_info = None
        def __init__(self, seq):
            self.engine = _Engine(seq)
            self.family = _Family()
            self.tokenizer = _Tok()
            self.metrics = Metrics()
        def render(self, body, resume=True):
            return body
        def encode_chat(self, rendered):
            return [10, 11, 12], [], None, None
        def shape_reply(self, sp, rendered):
            pass
        def sampling(self, body):
            return {}
        def stops(self, body):
            return body.get("stop") or []
        def max_tokens(self, body):
            return body.get("max_tokens")
        def admit(self, n):
            pass
        def new_id(self, prefix):
            return f"{prefix}_123"
        def decode(self, ids):
            return self.tokenizer.decode(ids)
        def log(self, msg):
            print("APP_LOG:", msg)

    app = _App([1, 2, 3])
    srv = make_server(app, "127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Non-streaming text + thinking + cache_read_input_tokens
        payload = json.dumps({"model": "kyojin-test", "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages", data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            d = json.loads(r.read().decode())
        assert d["id"] == "msg_123"
        assert d["type"] == "message"
        assert d["stop_reason"] == "end_turn"
        assert d["usage"]["cache_read_input_tokens"] == 12
        assert d["usage"]["input_tokens"] == 8
        think, text = d["content"]
        assert think.pop("signature")                      # clients on the AI SDK (opencode) replay only signed thinking
        assert think == {"type": "thinking", "thinking": "hmm"} and text == {"type": "text", "text": "Hello world"}

        # 2. Streaming SSE with tool_use
        app.engine._seq = [1, 4]
        payload2 = json.dumps({"model": "kyojin-test", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
        req2 = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages", data=payload2, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req2, timeout=5) as r:
            raw = r.read().decode()
        events = [ln[7:] for ln in raw.splitlines() if ln.startswith("event: ")]
        assert events[0] == "message_start"
        assert "content_block_start" in events
        assert "content_block_delta" in events
        assert "message_delta" in events
        assert events[-1] == "message_stop"
        assert '"stop_reason":"tool_use"' in raw

        # 3. A streamed thinking block is signed once, right before it closes; no other block is
        app.engine._seq = [1, 2]
        payload3 = json.dumps({"model": "kyojin-test", "max_tokens": 64, "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode()
        req3 = urllib.request.Request(f"http://127.0.0.1:{port}/v1/messages", data=payload3, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req3, timeout=5) as r:
            evs = [json.loads(ln[6:]) for ln in r.read().decode().splitlines() if ln.startswith("data: ")]
        of = {e["index"]: e["content_block"]["type"] for e in evs if e["type"] == "content_block_start"}
        thinking = [i for i, k in of.items() if k == "thinking"]
        signed = [n for n, e in enumerate(evs) if e.get("delta", {}).get("type") == "signature_delta"]
        assert thinking and [evs[n]["index"] for n in signed] == thinking
        assert all(evs[n]["delta"]["signature"] and evs[n + 1] == {"type": "content_block_stop", "index": evs[n]["index"]} for n in signed)
    finally:
        srv.shutdown()
        srv.server_close()


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def test_output_config_format_is_the_chat_routes_response_format():
    body = {"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]}
    out = anthropic_routes.chat_body({**body, "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}})
    assert out["response_format"] == {"type": "json_schema", "json_schema": {"name": "response", "schema": SCHEMA}}
    assert "response_format" not in anthropic_routes.chat_body({**body, "output_config": {"effort": "low"}})


@pytest.mark.parametrize("fmt", ["json", {"type": "grammar"}, {"type": "json_schema"}])
def test_output_config_format_that_cannot_be_enforced_is_refused(fmt):
    with pytest.raises(ChatError, match="output_config.format"):
        anthropic_routes.chat_body({"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}], "output_config": {"format": fmt}})


def test_output_config_format_is_a_constraint_the_server_compiles():
    from kyojin_core.server.structured import parse_response_format
    out = anthropic_routes.chat_body({"max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
                                      "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}}})
    assert parse_response_format(out["response_format"])[1] == SCHEMA
