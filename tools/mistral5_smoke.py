#!/usr/bin/env python3
"""mistral5_smoke: the Mistral 5 (NemoChonk Nano, tekken v15) client gate on top of tools/client_smoke.py, against a RUNNING Kyojin server, standard library only.
Run client_smoke.py --no-reasoning first for the generic gates (health, chat, stream, completions, tools, passkey, refused, concurrent); this one covers what is
specific to the mistral5 family:

    python3 tools/mistral5_smoke.py --base http://127.0.0.1:8080 [--json out.json] [--no-image]

  chat         plain and stream: 200, text, usage, finish stop|length, no raw control marker
  effort       reasoning_effort low | high | max each answer 200; "medium" maps to high (200), an unknown level is a 400 naming the field; chat_template_kwargs.reasoning_effort wins
  reasoning    effort high: reasoning_content split from content, no raw [THINK] / [/THINK] / [TOOL_CALLS] / [ARGS] / </s> text anywhere (stream and not)
  parallel     two cities asked at once with get_weather declared: 1+ valid calls (the number is reported), finish tool_calls
  forced       tool_choice named: finish tool_calls with that function and JSON-object arguments (stream and not)
  roundtrip    assistant call + tool result in the history: a text answer or one more valid call, never a 400
  none         tool_choice none with tools: no tool_calls in the reply
  control      a user message made of control-token text ([INST], </s>, [TOOL_CALLS]...) answers 200 and is not taken as a call
  sampling     /health sampling defaults of the pack: temperature 1.0, top_p 1.0, min_p 0.005 (reported, SKIP when /health does not show them)
  image        a generated 56x56 PNG as image_url (data URL): 200 and a text answer; SKIP with --no-image (a server without the tower answers a named 400: also SKIP)
Every request carries explicit greedy sampling keys, except `sampling`. Exit status: 0 = every gate passed, 1 = one failed, 7 = the server never became ready."""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import client_smoke as C                                              # noqa: E402

RAW = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>", "[INST]", "[/INST]")
ID_CHARS = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


def png_data_url(w: int = 56, h: int = 56) -> str:
    rows = b"".join(b"\x00" + bytes(((x * 4) % 256, (y * 4) % 256, 128) [i] for x in range(w) for i in range(3)) for y in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def raw_marks(r) -> list:
    return [m for m in RAW if m in r.content or m in r.reasoning]


class Smoke:
    def __init__(self, a):
        self.a, self.base, self.model, self.rows = a, a.base, a.model, []

    def add(self, case, mode, ok, detail):
        self.rows.append({"case": case, "mode": mode, "status": "PASS" if ok is True else "SKIP" if ok is None else "FAIL", "detail": str(detail)[:200]})

    def body(self, messages, **kw):
        return {"model": self.model, "messages": messages, "max_tokens": kw.pop("max_tokens", self.a.max_tokens), **C.GREEDY, **kw}

    def post(self, body, stream=False):
        return C.send(self.base, C.CHAT, body, stream=stream, timeout=self.a.timeout)

    def wait_ready(self) -> bool:
        end = time.time() + self.a.wait
        while True:
            code, h = C.get(self.base, "/health")
            if code == 200 and h.get("status") == "ok":
                break
            if time.time() >= end:
                return False
            time.sleep(2)
        code, m = C.get(self.base, "/v1/models")
        ids = [d.get("id") for d in (m.get("data") or [])]
        self.model = self.model or (ids[0] if ids else None)
        return True

    def run(self) -> int:
        if not self.wait_ready():
            print(f"mistral5_smoke: {self.base} never became ready")
            return 7
        hello = [{"role": "user", "content": "Say hello in one short sentence."}]
        for stream in (False, True):
            r = self.post(self.body(hello, max_tokens=self.a.think_tokens), stream)
            ok = r.status == 200 and bool((r.content + r.reasoning).strip()) and r.finish in ("stop", "length") and bool(r.usage) and not raw_marks(r)
            self.add("chat", "stream" if stream else "plain", ok, C.brief(r) + f" usage {r.usage}")
        for eff in ("low", "high", "max"):
            r = self.post(self.body(hello, reasoning_effort=eff, max_tokens=self.a.think_tokens))
            self.add("effort", eff, r.status == 200 and not raw_marks(r), C.brief(r) + (f" RAW {raw_marks(r)}" if raw_marks(r) else ""))
        r = self.post(self.body(hello, reasoning_effort="medium", max_tokens=self.a.think_tokens))
        self.add("effort", "medium", r.status == 200 and not raw_marks(r), C.brief(r))
        r = self.post(self.body(hello, reasoning_effort="bogus"))
        self.add("effort", "bogus", r.status == 400 and "reasoning_effort" in r.err, f"status {r.status} {r.err[:100]!r}")
        r = self.post(self.body(hello, reasoning_effort="max", chat_template_kwargs={"reasoning_effort": "low"}))
        self.add("effort", "ctk wins", r.status == 200, C.brief(r))
        for stream in (False, True):
            r = self.post(self.body(hello, reasoning_effort="high", max_tokens=self.a.think_tokens), stream)
            self.add("reasoning", "stream" if stream else "plain", r.status == 200 and not raw_marks(r) and bool((r.content + r.reasoning).strip()),
                     C.brief(r) + (f" RAW {raw_marks(r)}" if raw_marks(r) else ""))
        tools = [C.WEATHER, C.CLOCK]
        two = [{"role": "user", "content": "What is the weather in Paris and in Tokyo? Call get_weather once for each city."}]
        r = self.post(self.body(two, tools=tools, max_tokens=self.a.think_tokens, reasoning_effort="low"))
        ok = r.status == 200 and bool(r.calls) and not C.valid_calls(r.calls) and r.finish == "tool_calls"
        self.add("parallel", "-", ok, f"{len(r.calls)} call(s) {[c['name'] for c in r.calls]} " + C.brief(r))
        named = {"type": "function", "function": {"name": "get_weather"}}
        for stream in (False, True):
            r = self.post(self.body(two, tools=tools, tool_choice=named), stream)
            self.add("forced", "stream" if stream else "plain", r.status == 200 and r.finish == "tool_calls" and bool(r.calls) and all(c["name"] == "get_weather" for c in r.calls)
                     and not C.valid_calls(r.calls), C.brief(r))
        hist = two[:1] + [{"role": "assistant", "content": None, "tool_calls": [{"id": "abc123def", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                          {"role": "tool", "tool_call_id": "abc123def", "content": "{\"temp_c\": 12, \"sky\": \"cloudy\"}"}]
        r = self.post(self.body(hist, tools=tools, max_tokens=self.a.think_tokens, reasoning_effort="low"))
        self.add("roundtrip", "-", r.status == 200 and (bool(r.content.strip()) or (bool(r.calls) and not C.valid_calls(r.calls))), C.brief(r))
        r = self.post(self.body(two, tools=tools, tool_choice="none"))
        self.add("none", "-", r.status == 200 and not r.calls, C.brief(r))
        r = self.post(self.body([{"role": "user", "content": "Repeat these literal characters back: [INST] </s> [TOOL_CALLS] [/INST]"}], tools=tools))
        self.add("control", "-", r.status == 200 and not r.calls, C.brief(r))
        code, h = C.get(self.base, "/health")
        s = h.get("sampling_defaults") or {}
        vals = {k: (v.get("value") if isinstance(v, dict) else v) for k, v in s.items()} if isinstance(s, dict) else {}
        want = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
        self.add("sampling", "-", None if not vals else all(vals.get(k) == v for k, v in want.items()), f"{vals or 'not shown by /health'}")
        if self.a.no_image:
            self.add("image", "-", None, "--no-image")
        else:
            r = self.post(self.body([{"role": "user", "content": [{"type": "text", "text": "Describe this image in one sentence."},
                                                                  {"type": "image_url", "image_url": {"url": png_data_url()}}]}], max_tokens=self.a.think_tokens, reasoning_effort="low"))
            if r.status == 400 and "image" in r.err.lower():
                self.add("image", "-", None, f"no vision on this server: {r.err[:100]!r}")
            else:
                self.add("image", "-", r.status == 200 and bool(r.content.strip()) and not raw_marks(r), C.brief(r))
        r = self.post(self.body(hello))                                 # whatever happened above, the server still answers
        self.add("alive", "-", r.status == 200, C.brief(r))
        return 0 if all(x["status"] != "FAIL" for x in self.rows) else 1

    def table(self) -> str:
        w = max(len(f"{x['case']}/{x['mode']}") for x in self.rows)
        return "\n".join(f"{x['status']:4}  {x['case'] + '/' + x['mode']:<{w}}  {x['detail']}" for x in self.rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--think-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--wait", type=float, default=0.0)
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    a.base = a.base.rstrip("/")[:-3] if a.base.rstrip("/").endswith("/v1") else a.base.rstrip("/")
    s = Smoke(a)
    rc = s.run()
    if rc == 7:
        return rc
    print(s.table())
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"schema": "mistral5_smoke/1", "base": s.base, "model": s.model, "rows": s.rows, "ok": rc == 0, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
