#!/usr/bin/env python3
"""10-task agentic test pack for Mistral 5 (or any OpenAI-compatible /v1/chat/completions server).

Covers: single tool call, parallel tool calls, forced named tool_choice, tool_choice=none,
multi-turn tool round-trip, tool error recovery, strict response_format json_schema,
reasoning_effort + clean content split, vision image_url + tool call, and 100K-token
long-context needle retrieval.

Usage:
  python tools/mistral5_agentic_pack.py --port 8080
  python tools/mistral5_agentic_pack.py --host 127.0.0.1 --port 8080 --model mistral-5-nano --json-out out.json
  python tools/mistral5_agentic_pack.py --self-test
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class TaskResult:
    task_id: str
    passed: bool
    elapsed_s: float
    prompt_tokens: int
    completion_tokens: int
    detail: str
    error: str = ""


def _make_solid_png_b64(width: int = 128, height: int = 128, rgb: tuple[int, int, int] = (220, 20, 20)) -> str:
    """Build a valid RGB PNG purely with stdlib zlib/struct (no PIL dependency)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_row = b"\x00" + bytes(rgb) * width
    raw = raw_row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _post_chat(base_url: str, payload: dict[str, Any], timeout: float = 300.0, api_key: str = "local") -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _detect_model(base_url: str, api_key: str = "local") -> str:
    url = base_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    items = body.get("data") or []
    if items and isinstance(items[0], dict) and items[0].get("id"):
        return str(items[0]["id"])
    return "mistral-5-nano"


def _parse_args(tc: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    fn = tc.get("function") or {}
    name = str(fn.get("name") or "")
    raw = fn.get("arguments")
    if isinstance(raw, dict):
        return name, raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return name, parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return name, None
    return name, None


def _usage_counts(resp: dict[str, Any]) -> tuple[int, int]:
    u = resp.get("usage") or {}
    return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


def _msg_from(resp: dict[str, Any]) -> dict[str, Any]:
    choices = resp.get("choices") or []
    if not choices:
        return {}
    return choices[0].get("message") or {}


def t01_single_tool_call(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
    }]
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Use tools whenever external data is requested."},
            {"role": "user", "content": "What is the current weather in Lyon in celsius?"},
        ],
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    tcs = msg.get("tool_calls") or []
    pt, ct = _usage_counts(resp)
    if not tcs:
        raw_c = str(msg.get("content") or "")
        hint = " (unparsed [TOOL_CALLS] in content)" if "[TOOL_CALLS]" in raw_c else ""
        return TaskResult("t01_single_tool_call", False, time.perf_counter() - t0, pt, ct, f"no tool_calls{hint}")
    name, args = _parse_args(tcs[0])
    ok = name == "get_weather" and isinstance(args, dict) and "lyon" in str(args.get("city", "")).lower() and args.get("unit") == "celsius"
    return TaskResult("t01_single_tool_call", ok, time.perf_counter() - t0, pt, ct, f"fn={name} args={args}")


def t02_parallel_tool_calls(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    tools = [{
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Fetch latest stock price for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        },
    }]
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Call tools in parallel in a single turn whenever queries are independent."},
            {"role": "user", "content": "Fetch the stock prices for NVDA and AMD right now in parallel."},
        ],
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    tcs = msg.get("tool_calls") or []
    pt, ct = _usage_counts(resp)
    tickers = set()
    for tc in tcs:
        name, args = _parse_args(tc)
        if name == "get_stock_price" and isinstance(args, dict) and args.get("ticker"):
            tickers.add(str(args["ticker"]).upper())
    ok = len(tcs) >= 2 and {"NVDA", "AMD"}.issubset(tickers)
    return TaskResult("t02_parallel_tool_calls", ok, time.perf_counter() - t0, pt, ct, f"n_calls={len(tcs)} tickers={sorted(tickers)}")


def t03_forced_named_tool(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "run_sql",
                "description": "Execute a read-only SQL query.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "noop",
                "description": "Do nothing.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "run_sql"}},
        "messages": [{"role": "user", "content": "Count rows in the orders table."}],
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    tcs = msg.get("tool_calls") or []
    pt, ct = _usage_counts(resp)
    if not tcs:
        return TaskResult("t03_forced_named_tool", False, time.perf_counter() - t0, pt, ct, "no tool_calls")
    name, args = _parse_args(tcs[0])
    q = str((args or {}).get("query") or "").lower()
    ok = name == "run_sql" and "select" in q and "orders" in q
    return TaskResult("t03_forced_named_tool", ok, time.perf_counter() - t0, pt, ct, f"fn={name} query={q[:80]!r}")


def t04_tool_choice_none(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    tools = [{
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Compute arithmetic.",
            "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]},
        },
    }]
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 256,
        "tools": tools,
        "tool_choice": "none",
        "messages": [{"role": "user", "content": "What is 17 * 3? Answer with the number only."}],
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    tcs = msg.get("tool_calls") or []
    content = str(msg.get("content") or "")
    pt, ct = _usage_counts(resp)
    ok = (len(tcs) == 0) and ("51" in content) and ("[TOOL_CALLS]" not in content)
    return TaskResult("t04_tool_choice_none", ok, time.perf_counter() - t0, pt, ct, f"n_calls={len(tcs)} content={content.strip()[:60]!r}")


def t05_multi_turn_tool_roundtrip(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    tools = [{
        "type": "function",
        "function": {
            "name": "calc_invoice",
            "description": "Return the exact invoice total including tax for an invoice ID.",
            "parameters": {
                "type": "object",
                "properties": {"invoice_id": {"type": "string"}},
                "required": ["invoice_id"],
            },
        },
    }]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Always call calc_invoice for invoice totals, then report the exact amount."},
        {"role": "user", "content": "What is the exact total for invoice INV-904?"},
    ]
    r1 = _post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 512, "tools": tools, "messages": messages,
    }, timeout=timeout, api_key=api_key)
    m1 = _msg_from(r1)
    tcs = m1.get("tool_calls") or []
    pt1, ct1 = _usage_counts(r1)
    if not tcs:
        return TaskResult("t05_multi_turn_tool_roundtrip", False, time.perf_counter() - t0, pt1, ct1, "turn1: no tool_calls")
    name, args = _parse_args(tcs[0])
    call_id = str(tcs[0].get("id") or "call_1")
    if name != "calc_invoice" or "904" not in str((args or {}).get("invoice_id", "")):
        return TaskResult("t05_multi_turn_tool_roundtrip", False, time.perf_counter() - t0, pt1, ct1, f"turn1 bad call: {name} {args}")

    messages.append({"role": "assistant", "content": m1.get("content") or "", "tool_calls": tcs})
    messages.append({"role": "tool", "tool_call_id": call_id, "name": "calc_invoice", "content": json.dumps({"invoice_id": "INV-904", "total_eur": 1428.50})})
    r2 = _post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 512, "tools": tools, "messages": messages,
    }, timeout=timeout, api_key=api_key)
    m2 = _msg_from(r2)
    pt2, ct2 = _usage_counts(r2)
    text = str(m2.get("content") or "")
    ok = ("1428.50" in text or "1,428.50" in text or "1428,50" in text or "1 428,50" in text) and not (m2.get("tool_calls") or [])
    return TaskResult("t05_multi_turn_tool_roundtrip", ok, time.perf_counter() - t0, pt1 + pt2, ct1 + ct2, f"turn2={text.strip()[:80]!r}")


def t06_multi_turn_error_recovery(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    tools = [{
        "type": "function",
        "function": {
            "name": "read_config",
            "description": "Read a YAML configuration file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "If a tool returns an error with a hint path, retry with the hinted path."},
        {"role": "user", "content": "Read /etc/app/staging.yaml and tell me the database port."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_err1", "type": "function", "function": {"name": "read_config", "arguments": '{"path": "/etc/app/staging.yaml"}'}}],
        },
        {
            "role": "tool",
            "tool_call_id": "call_err1",
            "name": "read_config",
            "content": json.dumps({"error": "file_not_found", "hint": "Use /etc/app/prod.yaml instead."}),
        },
    ]
    resp = _post_chat(base_url, {
        "model": model, "temperature": 0.0, "max_tokens": 512, "tools": tools, "messages": messages,
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    tcs = msg.get("tool_calls") or []
    pt, ct = _usage_counts(resp)
    if not tcs:
        return TaskResult("t06_multi_turn_error_recovery", False, time.perf_counter() - t0, pt, ct, "did not retry tool call")
    name, args = _parse_args(tcs[0])
    path = str((args or {}).get("path") or "")
    ok = name == "read_config" and path == "/etc/app/prod.yaml"
    return TaskResult("t06_multi_turn_error_recovery", ok, time.perf_counter() - t0, pt, ct, f"retry fn={name} path={path!r}")


def t07_json_schema_strict(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    schema = {
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "status": {"type": "string", "enum": ["ok", "degraded", "down"]},
            "latency_ms": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["service", "status", "latency_ms", "tags"],
        "additionalProperties": False,
    }
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "health_report", "strict": True, "schema": schema},
        },
        "messages": [
            {"role": "user", "content": "Return JSON for service 'kyojin-api', status 'ok', latency_ms 42, tags ['mlx', 'v2']. Output raw JSON only."},
        ],
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    content = str(msg.get("content") or "").strip()
    pt, ct = _usage_counts(resp)
    try:
        obj = json.loads(content)
    except json.JSONDecodeError as exc:
        return TaskResult("t07_json_schema_strict", False, time.perf_counter() - t0, pt, ct, f"invalid JSON: {exc}; raw={content[:80]!r}")
    ok = (
        isinstance(obj, dict)
        and set(obj.keys()) == {"service", "status", "latency_ms", "tags"}
        and obj["service"] == "kyojin-api"
        and obj["status"] == "ok"
        and isinstance(obj["latency_ms"], int) and obj["latency_ms"] == 42
        and isinstance(obj["tags"], list) and len(obj["tags"]) >= 1
    )
    return TaskResult("t07_json_schema_strict", ok, time.perf_counter() - t0, pt, ct, f"json={obj}")


def t08_reasoning_effort_math(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 1024,
        "reasoning_effort": "high",
        "messages": [
            {"role": "user", "content": "A server processes 3 batches of 14 requests and 2 batches of 9 requests, then drops 5 duplicate requests. How many unique requests were processed? End with 'ANSWER: <integer>'."},
        ],
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    content = str(msg.get("content") or "")
    rc = msg.get("reasoning_content")
    pt, ct = _usage_counts(resp)
    clean_tags = "[THINK]" not in content and "[/THINK]" not in content
    ok = ("55" in content) and clean_tags
    return TaskResult(
        "t08_reasoning_effort_math",
        ok,
        time.perf_counter() - t0,
        pt,
        ct,
        f"has_reasoning={bool(rc)} clean_tags={clean_tags} tail={content.strip()[-50:]!r}",
    )


def t09_vision_image_plus_tool(base_url: str, model: str, timeout: float, api_key: str, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    png_b64 = _make_solid_png_b64(128, 128, (220, 20, 20))
    tools = [{
        "type": "function",
        "function": {
            "name": "log_visual_color",
            "description": "Record the dominant color observed in the image.",
            "parameters": {
                "type": "object",
                "properties": {"color": {"type": "string", "enum": ["red", "green", "blue", "white", "black"]}},
                "required": ["color"],
            },
        },
    }]
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 512,
        "tools": tools,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Look at this image and call log_visual_color with its dominant color."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
            ],
        }],
    }, timeout=timeout, api_key=api_key)
    msg = _msg_from(resp)
    tcs = msg.get("tool_calls") or []
    pt, ct = _usage_counts(resp)
    if not tcs:
        return TaskResult("t09_vision_image_plus_tool", False, time.perf_counter() - t0, pt, ct, f"no tool_calls; content={str(msg.get('content') or '')[:60]!r}")
    name, args = _parse_args(tcs[0])
    ok = name == "log_visual_color" and (args or {}).get("color") == "red"
    return TaskResult("t09_vision_image_plus_tool", ok, time.perf_counter() - t0, pt, ct, f"fn={name} args={args}")


def t10_long_ctx_100k_needle(base_url: str, model: str, timeout: float, api_key: str, ctx_tokens: int = 100000, **_: Any) -> TaskResult:
    t0 = time.perf_counter()
    needle = "RELEASE_TOKEN_7492_OMEGA"
    # ~35 Tekken tokens per log line -> target ~ctx_tokens (fits cleanly under 131072 at 100K)
    n_lines = max(20, ctx_tokens // 35)
    needle_idx = int(n_lines * 0.6)
    lines = []
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(f"[2026-12-17 19:{i % 60:02d}:00] AUDIT_KEY shard=04 token={needle} status=verified")
        else:
            lines.append(f"[2026-12-17 18:{i % 60:02d}:{i % 59:02d}] INFO worker=node-{i % 16:02d} batch={i} latency_ms={12 + (i % 37)} status=ok")
    haystack = "\n".join(lines)
    resp = _post_chat(base_url, {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": "Extract the exact AUDIT_KEY token from the log. Reply with the token only."},
            {"role": "user", "content": f"Log start:\n{haystack}\nLog end.\nWhat is the exact AUDIT_KEY token?"},
        ],
    }, timeout=max(timeout, 600.0), api_key=api_key)
    elapsed = time.perf_counter() - t0
    msg = _msg_from(resp)
    content = str(msg.get("content") or "")
    pt, ct = _usage_counts(resp)
    ok = needle in content
    tps = (pt / elapsed) if (pt and elapsed > 0) else 0.0
    return TaskResult(
        "t10_long_ctx_100k_needle",
        ok,
        elapsed,
        pt,
        ct,
        f"pt={pt} wall={elapsed:.1f}s ({tps:.0f} tok/s) reply={content.strip()[:60]!r}",
    )


TASKS = [
    t01_single_tool_call,
    t02_parallel_tool_calls,
    t03_forced_named_tool,
    t04_tool_choice_none,
    t05_multi_turn_tool_roundtrip,
    t06_multi_turn_error_recovery,
    t07_json_schema_strict,
    t08_reasoning_effort_math,
    t09_vision_image_plus_tool,
    t10_long_ctx_100k_needle,
]


def _run_self_test() -> int:
    """In-process mock server test validating all 10 tasks without a GPU."""
    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, *_: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock-mistral-5-nano"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            msgs = req.get("messages") or []
            tools = req.get("tools") or []
            tc_opt = req.get("tool_choice")
            rf = req.get("response_format") or {}
            last = msgs[-1]
            text = last.get("content")
            if isinstance(text, list):
                has_img = any(isinstance(p, dict) and p.get("type") == "image_url" for p in text)
                text_str = " ".join(p.get("text", "") for p in text if isinstance(p, dict))
            else:
                has_img = False
                text_str = str(text or "")

            msg: dict[str, Any] = {"role": "assistant", "content": ""}
            if rf.get("type") == "json_schema":
                msg["content"] = json.dumps({"service": "kyojin-api", "status": "ok", "latency_ms": 42, "tags": ["mlx", "v2"]})
            elif tc_opt == "none":
                msg["content"] = "51"
            elif isinstance(tc_opt, dict):
                msg["tool_calls"] = [{"id": "c3", "type": "function", "function": {"name": "run_sql", "arguments": '{"query": "SELECT COUNT(*) FROM orders"}'}}]
            elif last.get("role") == "tool" and last.get("name") == "calc_invoice":
                msg["content"] = "The exact total for INV-904 is 1428.50 EUR."
            elif last.get("role") == "tool" and last.get("name") == "read_config":
                msg["tool_calls"] = [{"id": "c6", "type": "function", "function": {"name": "read_config", "arguments": '{"path": "/etc/app/prod.yaml"}'}}]
            elif has_img:
                msg["tool_calls"] = [{"id": "c9", "type": "function", "function": {"name": "log_visual_color", "arguments": '{"color": "red"}'}}]
            elif "Lyon" in text_str and tools:
                msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Lyon", "unit": "celsius"}'}}]
            elif "NVDA" in text_str and "AMD" in text_str:
                msg["tool_calls"] = [
                    {"id": "c2a", "type": "function", "function": {"name": "get_stock_price", "arguments": '{"ticker": "NVDA"}'}},
                    {"id": "c2b", "type": "function", "function": {"name": "get_stock_price", "arguments": '{"ticker": "AMD"}'}},
                ]
            elif "INV-904" in text_str:
                msg["tool_calls"] = [{"id": "c5", "type": "function", "function": {"name": "calc_invoice", "arguments": '{"invoice_id": "INV-904"}'}}]
            elif "3 batches of 14" in text_str:
                msg["reasoning_content"] = "3*14 + 2*9 - 5 = 42 + 18 - 5 = 55."
                msg["content"] = "ANSWER: 55"
            elif "RELEASE_TOKEN_7492_OMEGA" in text_str:
                msg["content"] = "RELEASE_TOKEN_7492_OMEGA"

            body = json.dumps({
                "id": "mock",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": max(16, len(text_str) // 4), "completion_tokens": 16},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rc = run_pack(f"http://127.0.0.1:{port}", model="", timeout=30.0, api_key="mock", ctx_tokens=1000)
        return rc
    finally:
        srv.shutdown()
        srv.server_close()


def run_pack(
    base_url: str,
    model: str,
    timeout: float,
    api_key: str,
    only: set[str] | None = None,
    skip_100k: bool = False,
    ctx_tokens: int = 100000,
    json_out: str | None = None,
) -> int:
    if not model:
        model = _detect_model(base_url, api_key=api_key)
    results: list[TaskResult] = []
    for fn in TASKS:
        tid = fn.__name__
        if only and tid not in only:
            continue
        if skip_100k and tid == "t10_long_ctx_100k_needle":
            continue
        try:
            res = fn(base_url, model, timeout, api_key, ctx_tokens=ctx_tokens)
        except Exception as exc:
            res = TaskResult(tid, False, 0.0, 0, 0, "", error=f"{type(exc).__name__}: {exc}")
        results.append(res)
        status = "PASS" if res.passed else "FAIL"
        extra = f" err={res.error}" if res.error else ""
        print(f"[{status}] {res.task_id:<30s} {res.elapsed_s:6.2f}s  {res.detail}{extra}", flush=True)

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    print(f"\nSUMMARY: {passed}/{total} PASS (model={model}, url={base_url})", flush=True)
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump({"model": model, "base_url": base_url, "passed": passed, "total": total, "results": [asdict(r) for r in results]}, f, indent=2)
    return 0 if passed == total and total > 0 else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="10-task Mistral 5 agentic test pack (/v1/chat/completions).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--ctx-tokens", type=int, default=100000, help="Target prompt tokens for t10 (default 100000).")
    ap.add_argument("--skip-100k", action="store_true", help="Skip t10_long_ctx_100k_needle.")
    ap.add_argument("--only", default="", help="Comma-separated task IDs to run.")
    ap.add_argument("--json-out", default="", help="Optional path to write structured JSON results.")
    ap.add_argument("--self-test", action="store_true", help="Run all 10 tasks against an in-process mock server.")
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    base_url = args.base_url or f"http://{args.host}:{args.port}"
    only = {x.strip() for x in args.only.split(",") if x.strip()} or None
    return run_pack(
        base_url=base_url,
        model=args.model,
        timeout=args.timeout,
        api_key=args.api_key,
        only=only,
        skip_100k=args.skip_100k,
        ctx_tokens=args.ctx_tokens,
        json_out=args.json_out or None,
    )


if __name__ == "__main__":
    sys.exit(main())
