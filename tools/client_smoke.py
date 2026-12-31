#!/usr/bin/env python3
"""client_smoke: one client smoke gate for every served pack (V1 tools/hy4/client_smoke.py, made generic). It talks to a RUNNING
OpenAI-compatible Kyojin server over HTTP with the standard library only and prints one PASS / FAIL / SKIP table, plus an optional JSON file.

    python3 tools/client_smoke.py --base http://127.0.0.1:8080 [--json smoke.json] [--no-reasoning] [--no-tools] [--passkey-tokens 8192]

Cases (each one a gate; a refused or odd request must never leave the server stuck: the refused case is followed by a normal request)
  health       GET /health 200 (engine identity, native), GET /v1/models lists the served id
  chat         non-stream chat: 200, text, usage (prompt / completion / total), finish stop or length
  stream       stream chat with stream_options.include_usage: chunks, the usage chunk, [DONE], the same finish rules
  completions  raw /v1/completions: 200 and text
  tools        tool_choice required and named: a call to a declared function with JSON-object arguments, finish tool_calls (stream
               and non-stream); the round trip (assistant call + tool result) ends on a text answer or one more valid call
  reasoning    thinking on: reasoning_content split from content, no raw think tag in content; thinking off: no reasoning_content
  passkey      a ~--passkey-tokens prompt (default 8K) with a 6-digit key near its start: the key is in the ANSWER (not only the think block)
  temp07       temperature 0.7 / top_p 0.95 (stream and non-stream, seeded): readable text, no token loop
Every request carries its sampling keys (temperature 0, top_p 1, top_k 0, min_p 0, seed 0; temp07 overrides them): a pack's generation_config.json or a
--default-* flag on the server never changes what a case measures.
  refused      a malformed request gets a 400 that names its field, then a normal request still answers 200
  concurrent   --concurrency requests at once (default 4): all 200, none hangs

--no-reasoning: the pack has no thinking mode (reasoning skipped). --no-tools: the pack's template has no tool calls (tools skipped).
Exit status: 0 = every gate passed, 1 = a gate failed, 7 = the server never became ready (--wait seconds)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.request

CHAT, COMP = "/v1/chat/completions", "/v1/completions"
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "City name"}, "unit": {"type": "string", "enum": ["c", "f"]}},
    "required": ["city"]}}}
CLOCK = {"type": "function", "function": {"name": "get_time", "description": "Current local time of a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
DECLARED = ("get_weather", "get_time")
ASK = {"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool."}
HELLO = [{"role": "user", "content": "Say hello in one short sentence."}]
THINK_TAGS = ("<think>", "</think>")
GREEDY = {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0, "seed": 0}            # explicit on every request: the server's defaults (flag / pack) never decide a case


# ---------------------------------------------------------------------------------------------------------------- HTTP
class Rep:
    """one reply: status, finish_reason, usage, content, reasoning, tool calls [{name, args}], [DONE] seen, chunk count, error body"""

    def __init__(self):
        self.status, self.finish, self.usage, self.content, self.reasoning, self.calls = 0, None, None, "", "", []
        self.done, self.chunks, self.err, self.secs = True, 0, "", 0.0

    @property
    def text(self) -> str:
        return self.content + self.reasoning


def send(base: str, path: str, body: dict, stream: bool = False, timeout: float = 600) -> Rep:
    r, t0 = Rep(), time.perf_counter()
    body = dict(body, stream=stream)
    if stream:
        body.setdefault("stream_options", {"include_usage": True})
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            r.status = resp.status
            if not stream:
                j = json.loads(resp.read().decode("utf-8", "replace"))
                c = (j.get("choices") or [{}])[0]
                m = c.get("message") or {}
                r.finish, r.usage = c.get("finish_reason"), j.get("usage")
                r.content = (m.get("content") or "") + (c.get("text") or "")
                r.reasoning = m.get("reasoning_content") or ""
                r.calls = [{"name": t["function"]["name"], "args": t["function"]["arguments"]} for t in (m.get("tool_calls") or [])]
                return r
            slots: dict = {}
            r.done = False
            for raw in resp:
                if not raw.startswith(b"data: "):
                    continue
                d = raw[6:].decode("utf-8", "replace").strip()
                if d == "[DONE]":
                    r.done = True
                    break
                ch = json.loads(d)
                r.chunks += 1
                if ch.get("error"):
                    r.status, r.err = 500, d[:300]
                    return r
                r.usage = ch.get("usage") or r.usage
                for c in ch.get("choices") or []:
                    r.finish = c.get("finish_reason") or r.finish
                    dl = c.get("delta") or {}
                    r.content += (dl.get("content") or "") + (c.get("text") or "")
                    r.reasoning += dl.get("reasoning_content") or ""
                    for t in dl.get("tool_calls") or []:
                        s = slots.setdefault(t.get("index", 0), {"name": "", "args": ""})
                        s["name"] += (t.get("function") or {}).get("name") or ""
                        s["args"] += (t.get("function") or {}).get("arguments") or ""
            r.calls = [slots[k] for k in sorted(slots)]
            if not r.done:
                r.status, r.err = 500, "the stream ended without [DONE]"
    except urllib.error.HTTPError as e:
        r.status, r.err = e.code, e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError) as e:
        r.status, r.err = -1, f"{type(e).__name__}: {e}"
    finally:
        r.secs = time.perf_counter() - t0
    return r


def get(base: str, path: str, timeout: float = 30):
    try:
        with urllib.request.urlopen(base + path, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return e.code, {}
    except (urllib.error.URLError, OSError, ValueError):
        return -1, {}


# ---------------------------------------------------------------------------------------------------------------- checks
def brief(r: Rep) -> str:
    if r.status != 200:
        return f"status {r.status} {r.err[:120]!r}"
    think = f"reasoning {len(r.reasoning)} chars " if r.reasoning.strip() else ""
    return f"finish {r.finish} calls {[c['name'] for c in r.calls]} {think}content {r.content.strip()[:48]!r}"


def valid_calls(calls):
    for c in calls:
        if c["name"] not in DECLARED:
            return f"unknown function {c['name']!r}"
        try:
            if not isinstance(json.loads(c["args"]), dict):
                return f"arguments are not an object: {c['args'][:80]!r}"
        except ValueError:
            return f"arguments are not JSON: {c['args'][:80]!r}"
    return ""


def looped(text: str, n: int = 4, limit: int = 6) -> bool:
    """a token loop: one word n-gram repeated more than `limit` times"""
    w = text.split()
    seen: dict = {}
    for i in range(len(w) - n + 1):
        k = tuple(w[i:i + n])
        seen[k] = seen.get(k, 0) + 1
        if seen[k] > limit:
            return True
    return False


def chk_reply(r: Rep, stream: bool) -> tuple:
    if r.status != 200:
        return False, brief(r)
    if not (r.content.strip() or r.reasoning.strip() or r.calls):
        return False, "empty reply; " + brief(r)
    if r.finish not in ("stop", "length", "tool_calls"):
        return False, f"finish_reason {r.finish!r}; " + brief(r)
    u = r.usage or {}
    if not all(isinstance(u.get(k), int) for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
        return False, f"usage missing or incomplete {u!r}" + (" (stream_options.include_usage was set)" if stream else "")
    if stream and r.chunks < 2:
        return False, f"{r.chunks} chunk(s): not streamed"
    return True, brief(r)


def chk_call(name=None):
    def f(r: Rep, stream: bool) -> tuple:
        if r.status != 200:
            return False, brief(r)
        why = valid_calls(r.calls)
        if not r.calls or why or r.finish != "tool_calls":
            return False, (why or f"no tool call / finish_reason {r.finish!r}") + "; " + brief(r)
        if name and r.calls[0]["name"] != name:
            return False, f"named {name}, got {r.calls[0]['name']}"
        return True, brief(r)
    return f


def chk_final(r: Rep, stream: bool) -> tuple:
    if r.status != 200:
        return False, brief(r)
    why = valid_calls(r.calls)
    if why:
        return False, why
    if r.calls:
        return r.finish == "tool_calls", brief(r)
    return bool(r.content.strip()) and r.finish in ("stop", "length"), brief(r)


def chk_think_on(r: Rep, stream: bool) -> tuple:
    if r.status != 200:
        return False, brief(r)
    if not r.reasoning.strip():
        return False, "no reasoning_content with thinking on (use --no-reasoning for a pack without a thinking mode); " + brief(r)
    if any(t in r.content for t in THINK_TAGS):
        return False, "a raw think tag leaked into content; " + brief(r)
    if not r.content.strip() and r.finish != "length":
        return False, "no answer after the reasoning; " + brief(r)
    return True, f"reasoning {len(r.reasoning)} chars; " + brief(r)


def chk_think_off(r: Rep, stream: bool) -> tuple:
    if r.status != 200:
        return False, brief(r)
    if r.reasoning.strip():
        return False, f"reasoning_content with thinking off ({len(r.reasoning)} chars)"
    if any(t in r.content for t in THINK_TAGS):
        return False, "a raw think tag in content with thinking off; " + brief(r)
    return bool(r.content.strip()), brief(r)


def chk_sampled(r: Rep, stream: bool) -> tuple:
    ok, d = chk_reply(r, stream)
    if not ok:
        return ok, d
    if looped(r.content):
        return False, "token loop at temperature 0.7; " + brief(r)
    bad = sum(1 for ch in r.content if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\t\r"))
    if bad > max(2, len(r.content) // 50):
        return False, f"{bad} unreadable characters; " + brief(r)
    return True, d


# ---------------------------------------------------------------------------------------------------------------- passkey
FILLER = ("The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. ",
          "A river runs past the old mill, and the miller counts the sacks before the evening bell. ",
          "Every morning the baker lights the oven, shapes the loaves and waits for the first customers. ")


def passkey_prompt(chars: int, key: str, seed: int = 0) -> str:
    rnd = random.Random(seed)
    parts, n = [], 0
    while n < chars:
        s = FILLER[rnd.randrange(len(FILLER))]
        parts.append(s)
        n += len(s)
    head = "There is a pass key hidden inside a lot of irrelevant text. Find it and memorize it.\n\n"
    at = max(1, len(parts) // 10)                                      # near the start: the whole window lies between the key and the question
    parts.insert(at, f"The pass key is {key}. Remember it. {key} is the pass key. ")
    return head + "".join(parts) + "\n\nWhat is the pass key? Answer with the number only."


# ---------------------------------------------------------------------------------------------------------------- runner
class Smoke:
    def __init__(self, a):
        self.a, self.base, self.rows = a, a.base.rstrip("/"), []
        self.model = a.model

    def add(self, case, mode, ok, detail, secs=0.0):
        st = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        self.rows.append({"case": case, "mode": mode, "status": st, "detail": detail, "secs": round(secs, 2)})

    def body(self, messages, **kw):
        b = {"messages": messages, "max_tokens": self.a.max_tokens, **GREEDY}
        if self.model:
            b["model"] = self.model
        b.update(kw)
        return b

    def run_one(self, case, mode, path, body, check):
        stream = mode == "stream"
        r = send(self.base, path, body, stream, timeout=self.a.timeout)
        ok, d = check(r, stream)
        self.add(case, mode, ok, d, r.secs)
        return r

    def wait_ready(self) -> bool:
        t_end = time.time() + self.a.wait
        while True:
            code, _ = get(self.base, "/health")
            if code == 200:
                return True
            if time.time() > t_end:
                return False
            time.sleep(1.0)

    def health(self):
        code, h = get(self.base, "/health")
        ident = {k: h.get(k) for k in ("engine", "engine_sha", "engine_backend", "native", "family") if k in h}
        self.add("health", "-", code == 200 and h.get("status") == "ok", f"status {code} {ident}")
        if h.get("native") is False:
            self.add("health", "native", False, f"native=false external_deps={h.get('external_deps')}")
        code, m = get(self.base, "/v1/models")
        ids = [d.get("id") for d in (m.get("data") or [])]
        if not self.model and ids:
            self.model = ids[0]
        self.add("models", "-", code == 200 and bool(ids) and (self.model in ids), f"status {code} ids {ids}")
        self.ident = ident

    def run(self) -> int:
        if not self.wait_ready():
            print(f"client_smoke: {self.base} never answered /health in {self.a.wait:.0f} s", file=sys.stderr)
            return 7
        self.health()
        modes = ("plain", "stream")
        for m in modes:
            self.run_one("chat", m, CHAT, self.body(HELLO), chk_reply)
        comp = {"prompt": "The capital of France is", "max_tokens": 16, **GREEDY, **({"model": self.model} if self.model else {})}
        for m in modes:
            self.run_one("completions", m, COMP, comp, chk_reply)
        if self.a.no_tools:
            self.add("tools", "-", None, "--no-tools")
        else:
            for m in modes:
                self.run_one("tools.required", m, CHAT, self.body([ASK], tools=[WEATHER, CLOCK], tool_choice="required"), chk_call())
                self.run_one("tools.named", m, CHAT, self.body([ASK], tools=[WEATHER, CLOCK],
                                                                 tool_choice={"type": "function", "function": {"name": "get_weather"}}), chk_call("get_weather"))
                call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}}
                msgs = [ASK, {"role": "assistant", "content": None, "tool_calls": [call]},
                        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"city": "Paris", "temp": 18, "unit": "c", "sky": "sunny"})}]
                # the answer to a tool result may follow a thought at the server's default effort (a thinking-first model: Inkling 2 at 0.9),
                # and max_tokens counts the reasoning (OpenAI semantics): the reply budget is the thinking one, the check still wants an answer
                self.run_one("tools.result", m, CHAT, self.body(msgs, tools=[WEATHER, CLOCK], max_tokens=self.a.think_tokens), chk_final)
        if self.a.no_reasoning:
            self.add("reasoning", "-", None, "--no-reasoning")
        else:
            on = {"chat_template_kwargs": {"enable_thinking": True, "thinking": True}, "reasoning_effort": "low", "max_tokens": self.a.think_tokens}
            off = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
            for m in modes:
                self.run_one("reasoning.on", m, CHAT, self.body([{"role": "user", "content": "What is 17 + 25? Answer briefly."}], **on), chk_think_on)
                self.run_one("reasoning.off", m, CHAT, self.body(HELLO, **off), chk_think_off)
        self.passkey()
        for m in modes:
            self.run_one("temp07", m, CHAT, self.body([{"role": "user", "content": "Write two sentences about the sea."}],
                                                      temperature=0.7, top_p=0.95, seed=7, max_tokens=96), chk_sampled)
        self.refused()
        self.concurrent()
        return 0 if all(r["status"] != "FAIL" for r in self.rows) else 1

    def passkey(self):
        n = self.a.passkey_tokens
        if n <= 0:
            self.add("passkey", "-", None, "--passkey-tokens 0")
            return
        probe = passkey_prompt(4000, "000000", seed=1)
        r = send(self.base, CHAT, self.body([{"role": "user", "content": probe}], max_tokens=1), timeout=self.a.timeout)
        pt = (r.usage or {}).get("prompt_tokens")
        if r.status != 200 or not pt:
            self.add("passkey", "-", False, "calibration failed; " + brief(r))
            return
        cpt = len(probe) / pt                                          # chars per token of this tokenizer and template
        key = f"{random.Random(n).randrange(10 ** 5, 10 ** 6)}"
        prompt = passkey_prompt(int((n - 64) * cpt), key)
        extra = {} if self.a.no_reasoning else {"reasoning_effort": "low"}
        r = send(self.base, CHAT, self.body([{"role": "user", "content": prompt}], max_tokens=self.a.think_tokens, **extra), timeout=self.a.timeout)
        pt = (r.usage or {}).get("prompt_tokens") or 0
        ok = r.status == 200 and key in r.content
        why = "" if ok else ("key only in the think block; " if key in r.reasoning else "key not in the answer; ")
        if ok and pt < 0.8 * n:
            ok, why = False, f"prompt {pt} tokens < 80% of {n}; "
        self.add(f"passkey{n // 1024}K", "plain", ok, why + f"prompt {pt} tokens, answer {r.content.strip()[:40]!r}; " + (r.err[:80] if r.status != 200 else ""), r.secs)

    def refused(self):
        bad = self.body(HELLO, tools=[{"type": "function", "function": {"description": "no name"}}])
        r = send(self.base, CHAT, bad, timeout=self.a.timeout)
        self.add("refused", "plain", r.status == 400 and "tools" in r.err, f"status {r.status} {r.err[:100]!r}", r.secs)
        self.run_one("refused.after", "plain", CHAT, self.body(HELLO), chk_reply)

    def concurrent(self):
        n = self.a.concurrency
        if n <= 1:
            self.add("concurrent", "-", None, "--concurrency 1")
            return
        out = [None] * n

        def one(i):
            out[i] = send(self.base, CHAT, self.body([{"role": "user", "content": f"Count from 1 to {3 + i}."}], max_tokens=48), i % 2 == 1, self.a.timeout)
        ts = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(n)]
        t0 = time.perf_counter()
        for t in ts:
            t.start()
        for t in ts:
            t.join(self.a.timeout)
        hung = sum(1 for r in out if r is None)
        fails = [brief(r) for i, r in enumerate(out) if r is not None and not chk_reply(r, i % 2 == 1)[0]]
        self.add("concurrent", f"x{n}", not hung and not fails, f"{n - hung - len(fails)}/{n} ok" + (f", {hung} hung" if hung else "") + (f"; {fails[0]}" if fails else ""),
                 time.perf_counter() - t0)

    def table(self) -> str:
        w = max(len(r["case"]) for r in self.rows)
        lines = [f"{'case':<{w}}  {'mode':<6}  {'status':<6}  {'secs':>6}  detail"]
        for r in self.rows:
            lines.append(f"{r['case']:<{w}}  {r['mode']:<6}  {r['status']:<6}  {r['secs']:>6.2f}  {r['detail'][:150]}")
        n = {s: sum(1 for r in self.rows if r["status"] == s) for s in ("PASS", "FAIL", "SKIP")}
        lines.append(f"{n['PASS']} pass, {n['FAIL']} fail, {n['SKIP']} skip  ({self.base}, model {self.model})")
        return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8080", help="server root URL (without /v1)")
    ap.add_argument("--model", default=None, help="model id to send (default: the first id of /v1/models)")
    ap.add_argument("--max-tokens", type=int, default=64, help="reply budget of the short cases")
    ap.add_argument("--think-tokens", type=int, default=1024, help="reply budget of the reasoning and passkey cases (thinking included)")
    ap.add_argument("--passkey-tokens", type=int, default=8192, help="passkey prompt size in tokens (0 = skip); the server needs that window")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--no-reasoning", action="store_true", help="the pack has no thinking mode")
    ap.add_argument("--no-tools", action="store_true", help="the pack's template has no tool calls")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    ap.add_argument("--wait", type=float, default=0.0, help="seconds to wait for /health before giving up (exit 7)")
    ap.add_argument("--json", default=None, help="write the rows + the server identity to this file")
    a = ap.parse_args(argv)
    if a.base.rstrip("/").endswith("/v1"):
        a.base = a.base.rstrip("/")[:-3]
    s = Smoke(a)
    rc = s.run()
    if rc == 7:
        return rc
    print(s.table())
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"schema": "client_smoke/1", "base": s.base, "model": s.model, "identity": getattr(s, "ident", {}), "rows": s.rows,
                       "ok": rc == 0, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
