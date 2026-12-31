#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Real agentic multi-session load on an OpenAI-compatible server (stdlib only).

Every session = one coding agent: a system prompt and tool definitions shared by all sessions of a level, then two tasks of
two requests each (the model must call read_file with the right path, then answer an exact integer from the tool result).
The whole history is resent on every request, as agents do. --compactors K adds K sessions that send long compaction
(summary) prompts while the others decode. Every level has its own system prompt, so it starts with a cold prefix cache.

Reports per level: aggregate / per-user tok/s, TTFT median / p99 / max, the longest inter-token stall, cached prompt share,
valid tool calls, correct answers, failed requests, peak VRAM (nvidia-smi on this host, if present).

    python3 tools/agentic_sessions_bench.py --base-url http://127.0.0.1:8080 --levels 1,10,16,32,64 --json-out out.json

--real-gate is the frozen acceptance run: 4 lanes x 2 agentic tasks (4 requests each) at ~16-20K context, the pack's own sampling (no
temperature sent, a fixed seed per request), passkey + tool-call + French checks under load, a fresh-image vision probe, windowed speeds
from `usage`, and before / after deltas of the server's /v1/stats `telemetry`. Verdict: PASS | FAIL_QUALITY | FAIL_VISION | FAIL_SPEC | VOID
(exit 0 / 1 / 1 / 1 / 3). A reply cut at max_tokens (finish_reason `length`) is FAIL_QUALITY: it may be a loop. The JSON is one object. A/B: run A1, B1, B2, A2 with distinct --tag, then --compare-abba A1,B1,B2,A2.

    python3 tools/agentic_sessions_bench.py --real-gate --base-url http://127.0.0.1:8080 --expect-sha <sha> --tag a1 --json-out a1.json
    python3 tools/agentic_sessions_bench.py --compare-abba a1.json,b1.json,b2.json,a2.json
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import shutil
import socket
import statistics as st
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_bench import build_shared_prefix, discover_model, extract_answer  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file of the project and return its content.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "search_code", "description": "Search the project for a text pattern.",
                                      "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command in the project and return its output.",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]
RULES = ("You are a coding agent. Use the tools to read files; never guess their content. When a task names a file, call read_file "
         "with exactly that path first. After the tool result, answer in one short sentence and end with the line `ANSWER: <integer>`.")


def filler(rng, tokens):
    """log-like lines of about `tokens` tokens: none of them looks like a ledger key"""
    out = []
    for i in range(max(1, tokens // 14)):
        out.append(f"# log {i:04d}: worker-{rng.randrange(100)} flushed block {rng.randrange(10000)} status ok")
    return "\n".join(out)


def stream(args, messages, max_tokens, *, tools=TOOLS, seed=None):
    """one streamed chat request -> dict (text, calls, ttft, last, gaps, usage, timings, finish_reason, times = [(arrival, chars)], error).
    --sampling pack sends no temperature (the server applies the pack's sampling) and `seed` when given."""
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    if tools:
        body["tools"] = tools
    if getattr(args, "sampling", None) != "pack":
        body["temperature"] = 0
    elif seed is not None:
        body["seed"] = seed
    body.update(args.extra)
    req = urllib.request.Request(args.base_url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = {"text": "", "think": "", "calls": {}, "ttft": None, "gap": 0.0, "usage": {}, "timings": None, "times": [], "error": None,
         "finish_reason": None,
         "t0": time.perf_counter()}
    last = first = None
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            for raw in resp:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("error"):
                    r["error"] = json.dumps(ev["error"])[:300]
                if ev.get("usage"):
                    r["usage"] = ev["usage"]
                if ev.get("timings"):
                    r["timings"] = ev["timings"]
                for ch in ev.get("choices") or ():
                    r["finish_reason"] = ch.get("finish_reason") or r["finish_reason"]   # often on a chunk with an empty delta
                    d = ch.get("delta") or {}
                    think = d.get("reasoning_content") or d.get("reasoning") or ""
                    if not (d.get("content") or think or d.get("tool_calls")):
                        continue
                    now = time.perf_counter()
                    if last is None:
                        first, r["ttft"] = now, now - r["t0"]
                    else:
                        r["gap"] = max(r["gap"], now - last)
                    last = now
                    calls = [c.get("function") or {} for c in d.get("tool_calls") or ()]
                    r["times"].append((now, len(d.get("content") or "") + len(think)
                                       + sum(len(f.get("name") or "") + len(f.get("arguments") or "") for f in calls)))
                    r["text"] += d.get("content") or ""
                    r["think"] += think
                    for c in d.get("tool_calls") or ():
                        slot = r["calls"].setdefault(c.get("index", 0), {"name": "", "arguments": "", "parts": 0})
                        fn = c.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["arguments"] += fn.get("arguments") or ""
                        slot["parts"] += bool(fn.get("arguments"))        # argument fragments received: 1 = not streamed
    except Exception as exc:  # noqa: BLE001  (a failed request is the thing being counted)
        r["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    r["end"], r["first"], r["last"] = time.perf_counter(), first, last
    if r["error"] is None and r["ttft"] is None:
        r["error"] = "empty reply"
    return r


def call_ok(r, path):
    for c in r["calls"].values():
        try:
            if c["name"] == "read_file" and json.loads(c["arguments"]).get("path") == path:
                return True
        except (ValueError, AttributeError):
            pass
    return False


def session(args, level, sid, system, out):
    """--tasks tasks (at most two), two requests each; a missing tool call is counted and the recorded call is sent so the session goes on"""
    rng = random.Random(f"{args.seed}-{level}-{sid}")
    msgs = [{"role": "system", "content": system}]
    total = 0
    for task in range(args.tasks):
        path = f"data/s{sid}/{'ledger' if task == 0 else 'extra'}.txt"
        a, b = rng.randrange(100, 900), rng.randrange(100, 900)
        if task == 0:
            ask = f"Session {sid}. Read `{path}` with read_file, then compute ALPHA_{sid} plus BRAVO_{sid}."
            body, total = f"ALPHA_{sid} = {a}\nBRAVO_{sid} = {b}", a + b
        else:
            ask = f"Now read `{path}` with read_file and add CEDAR_{sid} to your previous answer."
            body, total = f"CEDAR_{sid} = {a}", total + a
        msgs.append({"role": "user", "content": ask})
        r = stream(args, msgs, args.max_tokens)
        good = r["error"] is None and call_ok(r, path)
        out.append(dict(r, sid=sid, kind="call", ok=good))
        cid = f"call_{sid}_{task}"
        msgs.append({"role": "assistant", "content": r["text"] if good else "",
                     "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]})
        msgs.append({"role": "tool", "tool_call_id": cid,
                     "content": filler(rng, args.blob_tokens // 2) + "\n" + body + "\n" + filler(rng, args.blob_tokens // 2)})
        r = stream(args, msgs, args.max_tokens)
        got = extract_answer(r["text"]) if r["error"] is None else None
        out.append(dict(r, sid=sid, kind="answer", ok=got == total, expected=total, got=got))
        msgs.append({"role": "assistant", "content": r["text"] or f"ANSWER: {total}"})


def compactor(args, level, k, system, stop, out):
    """long summary requests, one after the other, while the sessions run"""
    rng = random.Random(f"{args.seed}-compact-{level}-{k}")
    n = 0
    while not stop.is_set():
        body = "\n".join(f"turn {i}: inspected module_{rng.randrange(500)}.py, changed function f{rng.randrange(1000)}, tests {rng.choice(('pass', 'fail'))}"
                         for i in range(args.compact_tokens // 20))
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": f"Compaction {k}-{n}. Summarize this work log in five short bullet points, without tools:\n{body}"}]
        r = stream(args, msgs, args.max_tokens)
        out.append(dict(r, sid=f"c{k}", kind="compact", ok=r["error"] is None and bool(r["text"] or r["think"])))
        n += 1


def vram_poll(stop, peak):
    if not shutil.which("nvidia-smi"):
        return
    while not stop.is_set():
        try:
            v = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"], capture_output=True, text=True, timeout=5)
            peak[0] = max(peak[0], int(v.stdout.split()[0]))
        except (subprocess.SubprocessError, ValueError, IndexError):
            pass
        stop.wait(0.5)


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo = int(k)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (k - lo)


def run_level(args, n):
    tag = f"{args.seed}-{n}-{args.tag}"
    system = f"[deployment {tag}]\n{RULES}\n\n{build_shared_prefix(args.system_tokens, seed=args.seed)}"
    out, stop, peak = [], threading.Event(), [0]
    ts = [threading.Thread(target=session, args=(args, n, i, system, out)) for i in range(n)]
    cs = [threading.Thread(target=compactor, args=(args, n, k, system, stop, out)) for k in range(args.compactors if n > 1 else 0)]
    poll = threading.Thread(target=vram_poll, args=(stop, peak))
    poll.start()
    t0 = time.perf_counter()
    for t in cs + ts:
        t.start()
    for t in ts:
        t.join()
    stop.set()
    wall = time.perf_counter() - t0
    for t in cs:
        t.join()
    wall_all = time.perf_counter() - t0
    poll.join()
    turns = [r for r in out if r["kind"] != "compact"]
    comp = [r for r in out if r["kind"] == "compact"]
    tok = lambda r: int(r["usage"].get("completion_tokens") or 0)
    ttft = [r["ttft"] for r in turns if r["ttft"] is not None]
    rate = [(tok(r) - 1) / (r["last"] - r["first"]) for r in turns if r["first"] is not None and r["last"] > r["first"] and tok(r) > 4]
    later = [r for r in turns if r["usage"].get("prompt_tokens")]
    cached = sum((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for r in later)
    prompt = sum(r["usage"]["prompt_tokens"] for r in later)
    calls, ans = [r for r in turns if r["kind"] == "call"], [r for r in turns if r["kind"] == "answer"]
    res = {"sessions": n, "wall_s": round(wall, 2), "agg_tok_s": round(sum(tok(r) for r in out) / wall_all, 1),
           "turn_tok_s": round(sum(tok(r) for r in turns) / wall, 1), "user_tok_s": round(st.median(rate), 1) if rate else None,
           "ttft_p50": round(pct(ttft, 50) or 0, 2), "ttft_p99": round(pct(ttft, 99) or 0, 2), "ttft_max": round(max(ttft, default=0), 2),
           "stall_p99": round(pct([r["gap"] for r in turns], 99) or 0, 2), "stall_max": round(max((r["gap"] for r in turns), default=0), 2),
           "cached_share": round(cached / prompt, 3) if prompt else None, "prompt_tokens_max": max((r["usage"]["prompt_tokens"] for r in later), default=0),
           "calls_ok": f"{sum(r['ok'] for r in calls)}/{len(calls)}", "answers_ok": f"{sum(r['ok'] for r in ans)}/{len(ans)}",
           "compactions": len(comp), "compact_ttft_p50": round(pct([r["ttft"] for r in comp if r["ttft"] is not None], 50) or 0, 2),
           "failed": sum(r["error"] is not None for r in out), "errors": sorted({r["error"] for r in out if r["error"]})[:4],
           "vram_mib": peak[0]}
    if args.dump:
        res["requests"] = [{k: r.get(k) for k in ("sid", "kind", "ok", "ttft", "gap", "error", "finish_reason", "text", "calls", "expected", "got", "usage")} for r in out]
    return res


COLS = ("sessions", "agg_tok_s", "user_tok_s", "ttft_p50", "ttft_p99", "ttft_max", "stall_max", "cached_share", "calls_ok", "answers_ok",
        "compactions", "failed", "vram_mib", "wall_s")


# ---------------------------------------------------------------------------------------------------------------- --real-gate
# Frozen protocol: changing one of these changes what a verdict means (harness_sha256 then refuses to compare the runs).
GATE_N, GATE_TASKS = 4, 2
GATE_FROZEN = {"levels": str(GATE_N), "tasks": GATE_TASKS, "system_tokens": 1200, "blob_tokens": 400, "max_tokens": 2048, "compactors": 0}
GATE_CTX_TARGET = 17000                  # first prompt of a lane; the history grows it to ~19K
GATE_CTX_MIN, GATE_CTX_MAX = 15000, 22000
GATE_MIN_STEADY_S = 0.5                  # shortest all-lanes-decoding time that gives a number
GATE_MIN_MAC_MHZ = 1550
RESERVED_EXTRA = {"temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "max_completion_tokens", "messages", "tools", "stream",
                  "stream_options", "presence_penalty", "frequency_penalty", "repetition_penalty", "repeat_penalty", "model"}
GATE_RULES = ("You are a coding agent. Use the tools to read files; never guess their content. When a task names a file, call read_file "
              "with exactly that path first. The file names one passkey of the log you were given. After the tool result, write a short "
              "report of about 150 words about the log, then end with the line `ANSWER: <integer value of that passkey>`.")
FRENCH_RULE = "Always answer in French. Réponds toujours en français."
_FR = set("le la les des est une un et dans que pour avec sont sur du au aux ce cette ces il elle nous journal fichier valeur".split())
_EN = set("the is are and of to in with this that these it we was were be file value".split())
COLORS = {"red": ((220, 20, 20), ("red", "rouge")), "green": ((20, 160, 40), ("green", "vert", "verte")),
          "blue": ((20, 60, 220), ("blue", "bleu", "bleue")), "yellow": ((240, 220, 20), ("yellow", "jaune"))}


def sha256_text(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else p.encode())
        h.update(b"\0")
    return h.hexdigest()


def harness_sha256():
    here = os.path.dirname(os.path.abspath(__file__))
    parts = []
    for name in (os.path.basename(__file__), "agent_bench.py"):
        with open(os.path.join(here, name), "rb") as fh:
            parts.append(fh.read())
    return sha256_text(*parts)


def is_french(text):
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ]+", re.sub(r"(?s)<think>.*?</think>", " ", text).lower())
    fr, en = sum(w in _FR for w in words), sum(w in _EN for w in words)
    return fr >= 3 and fr > en


def make_png(tag, size=224):
    """-> (color name, PNG bytes): a white image with one large colored square; a noise strip makes every tag a new image (a fresh encode)"""
    digest = hashlib.sha256(tag.encode()).digest()
    name = sorted(COLORS)[digest[0] % len(COLORS)]
    rgb, rng = bytes(COLORS[name][0]), random.Random(digest)
    rows = []
    for y in range(size):
        if y >= size - 4:
            row = bytes(rng.randrange(256) for _ in range(size * 3))
        elif size // 5 <= y < size * 4 // 5:
            row = b"\xff" * (3 * (size // 5)) + rgb * (size * 4 // 5 - size // 5) + b"\xff" * (3 * (size - size * 4 // 5))
        else:
            row = b"\xff" * (size * 3)
        rows.append(b"\0" + row)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b""))
    return name, png


def get_json(args, path):
    try:
        with urllib.request.urlopen(args.base_url + path, timeout=30) as r:
            out = json.loads(r.read().decode())
        return out if isinstance(out, dict) else {}
    except Exception:  # noqa: BLE001  (missing telemetry voids the run)
        return {}


def request_seed(args, *key):
    return int(sha256_text(str(args.seed), *map(str, key))[:7], 16)


def calibrate(args):
    """tokens per filler line of this tokenizer, from the usage of two one-token requests (None = no usage)"""
    sizes = []
    for n in (50, 250):
        msgs = [{"role": "user", "content": f"calibration {args.tag} {n}\n" + filler(random.Random(f"cal-{n}"), 14 * n)}]
        sizes.append(int(stream(args, msgs, 1, tools=None, seed=1)["usage"].get("prompt_tokens") or 0))
    per = (sizes[1] - sizes[0]) / 200
    return per if per > 0 else None


def lane_script(args, sid, per_line):
    """the fixed text of one lane: [(path, user message, tool result, expected passkey)] for both tasks"""
    rng = random.Random(f"{args.seed}-gate-{sid}")
    keys = [rng.randrange(100000, 1000000), rng.randrange(100000, 1000000)]
    lines = max(3, int((GATE_CTX_TARGET - args.system_tokens - 600) / per_line))

    def part():
        return filler(rng, 14 * (lines // 3))

    paths = [f"data/s{sid}/ledger.txt", f"data/s{sid}/extra.txt"]
    first = (f"Session {sid}. Project log:\n{part()}\nPASSKEY_A_{sid} = {keys[0]}\n{part()}\nPASSKEY_B_{sid} = {keys[1]}\n{part()}\n\n"
             f"Read `{paths[0]}` with read_file, then report the passkey it names.")
    asks = [first, f"Now read `{paths[1]}` with read_file and report the passkey it names."]
    results = [f"{filler(rng, args.blob_tokens // 2)}\nREPORT_KEY = PASSKEY_{c}_{sid}\n{filler(rng, args.blob_tokens // 2)}" for c in "AB"]
    return list(zip(paths, asks, results, keys))


def measured_refusal(before, after) -> bool:
    """did the gate of GATE_N lanes refuse drafting on measured prices in THIS run? A refusal left from an earlier run counts only when the
    gate saw rounds of that width again (its obs counter moved)."""
    if not after or after.get("state") != "off" or not (after.get("pms") or 0) > 0 or not (after.get("sms") or 0) > 0:
        return False
    if not before or before.get("state") != "off" or before.get("source") != after.get("source"):
        return True
    return after.get("obs") is not None and after.get("obs") != before.get("obs")


def penalty_skip(sampling) -> str | None:
    """why the pack's sampling keeps every request of the run plain: a penalized request never drafts"""
    off = {"presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}
    on = [f"{k}={v}" for k, d in off.items() if (v := ((sampling or {}).get(k) or {}).get("value", d)) != d]
    return f"sampling penalties disable drafting: {', '.join(on)}" if on else None


def gate_session(args, sid, system, script, barrier, out):
    """two tasks of two requests; the lanes start each request together so that their decode windows overlap"""
    msgs = [{"role": "system", "content": system}]
    turn = 0

    def ask():
        nonlocal turn
        try:
            barrier.wait(args.timeout)
        except threading.BrokenBarrierError:
            pass
        turn += 1
        return stream(args, msgs, args.max_tokens, seed=request_seed(args, sid, turn))

    try:
        for task, (path, question, result, key) in enumerate(script):
            msgs.append({"role": "user", "content": question})
            r = ask()
            good = r["error"] is None and call_ok(r, path)
            out.append(dict(r, sid=sid, turn=turn, task=task, kind="call", ok=good))
            cid = f"call_{sid}_{task}"
            msgs.append({"role": "assistant", "content": r["text"] if good else "",
                         "tool_calls": [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": path})}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
            r = ask()
            got = extract_answer(r["text"]) if r["error"] is None else None
            out.append(dict(r, sid=sid, turn=turn, task=task, kind="answer", ok=got == key, expected=key, got=got,
                            french=is_french(r["text"]) if args.lang == "fr" else None))
            msgs.append({"role": "assistant", "content": r["text"] or f"ANSWER: {key}"})
    except BaseException:
        barrier.abort()
        raise


def vision_probe(args):
    color, png = make_png(f"{args.seed}-{args.tag}")
    msgs = [{"role": "user", "content": [
        {"type": "text", "text": "What is the color of the square in this image? Name that color only."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]}]
    r = stream(args, msgs, args.max_tokens, tools=None, seed=request_seed(args, "vision"))
    said = set(re.findall(r"[a-z]+", re.sub(r"(?s)<think>.*?</think>", " ", r["text"]).lower()))
    named = {c for c, (_, words) in COLORS.items() if said & set(words)}
    return {"ok": r["error"] is None and r["finish_reason"] != "length" and named == {color}, "expected": color, "reply": r["text"][:200],
            "finish_reason": r["finish_reason"], "error": r["error"]}


def _segments(reqs, want):
    """time segments where want(number decoding, number prefilling) holds -> [(start, end, number decoding)]"""
    ev = []
    for r in reqs:
        if r["error"] is None and r["first"] is not None:
            ev += [(r["t0"], 0, 1), (r["first"], 0, -1), (r["first"], 1, 1), (r["last"], 1, -1)]
    ev.sort()
    n, out, prev = [0, 0], [], None            # [prefilling, decoding]
    for t, kind, d in ev:
        if prev is not None and t > prev and want(n[1], n[0]):
            out.append((prev, t, n[1]))
        n[kind] += d
        prev = t
    return out


def tokens_in(r, segs):
    """completion tokens (usage) of `r` generated inside `segs`: the tokens after the first are spread over the arrival intervals in
    proportion to the text each arrival carried (the number of SSE chunks is never a token count)"""
    total = int((r["usage"] or {}).get("completion_tokens") or 0) - 1
    pts = r["times"]
    chars = sum(c for _, c in pts[1:])
    if total <= 0 or chars <= 0:
        return 0.0
    inside = 0.0
    for (a, _), (b, c) in zip(pts, pts[1:]):
        if b > a:
            inside += c * sum(max(0.0, min(b, e) - max(a, s)) for s, e, _ in segs) / (b - a)
        elif any(s <= b <= e for s, e, _ in segs):
            inside += c
    return total * inside / chars


def windows(reqs, n):
    cold = [r["ttft"] for r in reqs if r["turn"] == 1 and r["error"] is None and r["ttft"] is not None]
    steady = _segments(reqs, lambda dec, pre: dec == n)
    dur = sum(b - a for a, b, _ in steady)
    decoded = [r for r in reqs if r["error"] is None and r["first"] is not None]
    per = {}
    for r in decoded:
        per[r["sid"]] = per.get(r["sid"], 0.0) + tokens_in(r, steady)
    measured = dur >= GATE_MIN_STEADY_S and sum(per.values()) > 0
    mixed = _segments(reqs, lambda dec, pre: dec >= 1 and pre >= 1)
    mdur, lane_s = sum(b - a for a, b, _ in mixed), sum((b - a) * k for a, b, k in mixed)
    mtok = sum(tokens_in(r, mixed) for r in decoded)
    rate = [(int(r["usage"].get("completion_tokens") or 0) - 1) / (r["last"] - r["first"]) for r in decoded
            if r["last"] > r["first"] and int(r["usage"].get("completion_tokens") or 0) > 4]
    span = max((r["end"] for r in reqs), default=0) - min((r["t0"] for r in reqs), default=0)
    return {"ttft_cold": {"p50": round(pct(cold, 50), 4) if cold else None, "max": round(max(cold), 4) if cold else None},
            "decode_during_prefill": {"seconds": round(mdur, 3), "agg_tok_s": round(mtok / mdur, 2) if mdur > 0 else None,
                                      "user_tok_s": round(mtok / lane_s, 2) if lane_s > 0 else None},
            "decode_4u_steady": {"seconds": round(dur, 3), "user_tok_s": round(st.median(per.values()) / dur, 2) if measured else None,
                                 "agg_tok_s": round(sum(per.values()) / dur, 2) if measured else None},
            "stall_max": round(max((r["gap"] for r in reqs), default=0), 4),
            "user_tok_s": round(st.median(rate), 2) if rate else None,
            "agg_tok_s": round(sum(int(r["usage"].get("completion_tokens") or 0) for r in reqs) / span, 2) if span > 0 else None}


def free_ram_gib():
    try:
        if sys.platform == "darwin":
            txt = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page = int(re.search(r"page size of (\d+)", txt).group(1))
            pages = sum(int(re.search(rf"Pages {k}:\s+(\d+)", txt).group(1)) for k in ("free", "inactive", "speculative"))
            return round(pages * page / 2 ** 30, 1)
        with open("/proc/meminfo", encoding="ascii") as fh:
            return round(int(re.search(r"MemAvailable:\s+(\d+)", fh.read()).group(1)) / 2 ** 20, 1)
    except (OSError, subprocess.SubprocessError, AttributeError):
        return None


def gpu_others(server_pid):
    """pids of other compute processes on this host's GPU (None = cannot tell). macOS lists no GPU clients without sudo: model-serving
    processes that hold over 4 GiB or burn CPU count as sharing."""
    def run(cmd):
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return p.stdout if p.returncode == 0 else None

    try:
        if shutil.which("nvidia-smi"):
            txt = run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
            pids = None if txt is None else {int(x) for x in txt.split() if x.isdigit()}
        elif shutil.which("rocm-smi"):
            txt = run(["rocm-smi", "--showpids", "--json"])
            pids = None if txt is None else {int(x) for x in re.findall(r'"PID(\d+)"', txt)}
        elif sys.platform == "darwin":
            txt = run(["ps", "-axo", "pid=,rss=,%cpu=,command="])
            pids = None
            if txt is not None:
                pids = set()
                for line in txt.splitlines():
                    f = line.split(None, 3)
                    if (len(f) == 4 and re.search(r"llama|ollama|mlx|lmstudio|LM Studio|vllm|kyojin_core\.server", f[3])
                            and (int(f[1]) > 4 * 2 ** 20 or float(f[2]) > 20)):
                        pids.add(int(f[0]))
        else:
            return None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None if pids is None else sorted(pids - {server_pid, os.getpid()})


def is_local(url):
    return (urllib.parse.urlsplit(url).hostname or "") in ("127.0.0.1", "localhost", "::1", socket.gethostname())


def local_sha():
    try:
        return subprocess.check_output(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, timeout=5).decode().strip()
    except (OSError, subprocess.SubprocessError):
        return None


def sha_matches(server, expect):
    a, b = (server or "").lower(), expect.lower()
    return len(a) >= 7 and len(b) >= 7 and "+" not in a and (a.startswith(b) or b.startswith(a))


def run_gate(args):
    """the frozen run -> the report (one JSON object)"""
    args.tag = args.tag or f"{int(time.time())}-{os.getpid()}-{random.SystemRandom().randrange(10 ** 6)}"
    local = is_local(args.base_url)
    health = get_json(args, "/health")
    per_line = calibrate(args)

    def system_of(tag):
        return (f"[deployment {tag}]\n{GATE_RULES}\n{FRENCH_RULE if args.lang == 'fr' else ''}\n\n"
                f"{build_shared_prefix(args.system_tokens, seed=args.seed)}")

    scripts = [lane_script(args, i, per_line or 16.0) for i in range(GATE_N)]
    prompts = sha256_text(json.dumps([system_of("TAG"), scripts, TOOLS, args.lang, args.vision, args.extra, args.max_tokens], sort_keys=True))
    before_stats = get_json(args, "/v1/stats")
    before = before_stats.get("telemetry") or {}
    others, probes = set(), []

    def gpu_probe():
        found = gpu_others(before.get("pid")) if local else None
        if found is not None:
            probes.append(found)
            others.update(found)

    gpu_probe()
    out, barrier = [], threading.Barrier(GATE_N)
    ts = [threading.Thread(target=gate_session, args=(args, i, system_of(args.tag), scripts[i], barrier, out)) for i in range(GATE_N)]
    for t in ts:
        t.start()
    gpu_probe()
    for t in ts:
        t.join()
    gpu_probe()
    vision = vision_probe(args) if args.vision else None
    after_stats = get_json(args, "/v1/stats")
    after = after_stats.get("telemetry") or {}

    def delta(k):
        a, b = before.get(k), after.get(k)
        return None if a is None or b is None else b - a

    counters = {f"delta_{k}": delta(k) for k in ("spec_steps", "plain_steps", "spec_drafted", "spec_accepted", "vision_encodes", "replies")}
    drafted = counters["delta_spec_drafted"]
    head = True if True in (before.get("spec_head_loaded"), after.get("spec_head_loaded")) else after.get("spec_head_loaded")
    sampling = after_stats.get("sampling_defaults") or health.get("sampling_defaults")
    rounds = [sum(int((r["timings"] or {}).get("spec_rounds") or 0) for r in out if r["task"] == t) for t in range(GATE_TASKS)]
    timed = bool(out) and all(r["timings"] for r in out)
    prompts_n = [int(r["usage"].get("prompt_tokens") or 0) for r in out]
    first_n = [int(r["usage"].get("prompt_tokens") or 0) for r in out if r["turn"] == 1]
    ctx_mean, ctx_max = round(st.mean(prompts_n)) if prompts_n else 0, max(prompts_n, default=0)
    win = windows(out, GATE_N)
    price = (after.get("gate_prices") or {}).get(str(GATE_N))
    refused = bool(win["decode_4u_steady"]["user_tok_s"]) and measured_refusal((before.get("gate_prices") or {}).get(str(GATE_N)), price)
    skip = penalty_skip(sampling)
    calls, ans = [r for r in out if r["kind"] == "call"], [r for r in out if r["kind"] == "answer"]
    total = GATE_N * GATE_TASKS
    calls_n, ans_n, fr_n = sum(r["ok"] for r in calls), sum(r["ok"] for r in ans), sum(bool(r["french"]) for r in ans)
    failed = sum(r["error"] is not None for r in out)
    finish = {}
    for r in out:
        k = r["finish_reason"] or "none"
        finish[k] = finish.get(k, 0) + 1
    truncated = finish.get("length", 0)
    quality = {"truncated_requests": truncated, "finish_reasons": finish, "calls_ok": f"{calls_n}/{total}", "answers_ok": f"{ans_n}/{total}", "french_ok": f"{fr_n}/{total}" if args.lang == "fr" else None,
               "failed_requests": failed, "errors": sorted({r["error"] for r in out if r["error"]})[:4], "vision": vision}

    fails = []                                   # (verdict, reason), most important first
    if calls_n != total:
        fails.append(("FAIL_QUALITY", f"read_file tool calls {calls_n}/{total}"))
    if ans_n != total:
        fails.append(("FAIL_QUALITY", f"passkeys {ans_n}/{total}"))
    if args.lang == "fr" and fr_n != total:
        fails.append(("FAIL_QUALITY", f"French replies {fr_n}/{total}"))
    if failed:
        fails.append(("FAIL_QUALITY", f"failed requests {failed}"))
    if truncated:
        fails.append(("FAIL_QUALITY", f"replies truncated at max_tokens {truncated}"))
    if vision is not None and not vision["ok"]:
        fails.append(("FAIL_QUALITY", f"vision reply (expected {vision['expected']})"))
    if vision is not None and (counters["delta_vision_encodes"] or 0) < 1:
        fails.append(("FAIL_VISION", "delta_vision_encodes < 1"))
    if head and not refused and not skip:
        if counters["delta_spec_steps"] == 0:
            fails.append(("FAIL_SPEC", "draft head loaded, no spec step, no measured gate refusal"))
        elif timed and rounds[1] == 0:
            fails.append(("FAIL_SPEC", "no spec round in task 2 (after the prefix-cache hit), no measured gate refusal"))

    server_sha = after_stats.get("engine_sha") or health.get("engine_sha")
    natives = (before_stats.get("native"), after_stats.get("native"))
    mhz = args.mac_gpu_mhz
    voids = []
    if not before or not after:
        voids.append("telemetry_missing")
    if natives != (True, True):
        voids.append("native_false" if False in natives else "native_unknown")
    if args.expect_sha and not sha_matches(server_sha, args.expect_sha):
        voids.append(f"sha_mismatch: server {server_sha} != expected {args.expect_sha}")
    if others:
        voids.append(f"gpu_shared: pids {sorted(others)}")
    if mhz is not None and mhz < GATE_MIN_MAC_MHZ:
        voids.append(f"mac_gpu_clock: {mhz} MHz < {GATE_MIN_MAC_MHZ}")
    if before and after:
        if before.get("pid") != after.get("pid") or any((v or 0) < 0 for v in counters.values()):
            voids.append("server_restarted")
        if (counters["delta_replies"] or 0) > len(out) - failed + bool(vision and not vision["error"]):
            voids.append("foreign_requests: the server answered other clients during the run")
        if head is None:
            voids.append("spec_head_unknown")
    if per_line is None:
        voids.append("calibration_failed: no usage.prompt_tokens")
    if not first_n or min(first_n) < GATE_CTX_MIN or ctx_max > GATE_CTX_MAX:
        voids.append(f"ctx_out_of_range: smallest first prompt {min(first_n, default=0)}, max {ctx_max}")
    if any(((r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0) > 0.5 * (r["usage"].get("prompt_tokens") or 1)
           for r in out if r["turn"] == 1):
        voids.append("turn1_not_cold: a tag serves one run only")
    if not failed and win["decode_4u_steady"]["agg_tok_s"] is None:
        voids.append("no_4u_overlap: the lanes never decoded together long enough")
    if not args.vision and health.get("vision"):
        voids.append("vision_skipped: the server serves a vision tower")

    keep = ("sid", "turn", "kind", "ok", "ttft", "gap", "error", "finish_reason", "usage", "expected", "got", "french") + (("text", "think", "calls", "timings") if args.dump else ())
    return {"mode": "real-gate", "verdict": "VOID" if voids else fails[0][0] if fails else "PASS", "void_reasons": voids,
            "fail_reasons": [f"{v}: {why}" for v, why in fails],
            "commit": {"server_sha": server_sha, "local_sha": local_sha() if args.expect_sha else None, "expect_sha": args.expect_sha},
            "machine": socket.gethostname(), "backend": after_stats.get("engine_backend"), "model": args.model, "N": GATE_N,
            "ctx_mean": ctx_mean, "ctx_max": ctx_max, "sampling_mode": "pack", "sampling_defaults": sampling,
            "lang": args.lang, "vision_active": args.vision, "tag": args.tag, "seed": args.seed, "harness_sha256": harness_sha256(),
            "prompts_sha256": prompts, "free_ram_gib": free_ram_gib(), "gpu_shared": bool(others) if probes else None,
            "mac_gpu_mhz": mhz, "quality": quality, "windows": win,
            "counters": {**counters, "spec_accept_pct": round(100 * counters["delta_spec_accepted"] / drafted, 1) if drafted else None,
                         "gate_measured_price": price,
                         "spec_skip_reason": skip, "arena_active": after.get("arena_active"), "spec_head_loaded": head,
                         "spec_rounds_by_task": rounds if timed else None},
            "requests": [{k: r.get(k) for k in keep} for r in sorted(out, key=lambda r: (r["sid"], r["turn"]))]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--levels", default=None, help="default 1,10,16,32,64")
    ap.add_argument("--system-tokens", type=int, default=None, help="shared handbook after the rules (tools come on top; default 900)")
    ap.add_argument("--blob-tokens", type=int, default=None, help="filler of each tool result (default 400)")
    ap.add_argument("--max-tokens", type=int, default=None, help="default 160")
    ap.add_argument("--compactors", type=int, default=None, help="default 0")
    ap.add_argument("--compact-tokens", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tag", default="", help="part of the shared prompt: another tag = a cold prefix cache")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--extra", default="{}", help="JSON merged into every request body")
    ap.add_argument("--tasks", type=int, default=None, choices=(1, 2), help="tasks per session (default 2; 1 keeps the large levels short)")
    ap.add_argument("--sampling", choices=("greedy", "pack"), default=None, help="greedy = temperature 0 (default); pack = send no temperature")
    ap.add_argument("--real-gate", action="store_true", help="the frozen acceptance run (see above)")
    ap.add_argument("--lang", choices=("fr", "en"), default="fr", help="--real-gate: fr also checks that the replies are French")
    ap.add_argument("--no-vision", dest="vision", action="store_false", help="--real-gate: a text-only model (VOID if the server has a tower)")
    ap.add_argument("--expect-sha", default=None, help="--real-gate: VOID unless the server runs this commit, clean")
    ap.add_argument("--mac-gpu-mhz", type=float, default=None, help="--real-gate: GPU clock observed outside (powermetrics needs sudo)")
    ap.add_argument("--compare-abba", default=None, metavar="A1,B1,B2,A2", help="compare --real-gate JSON files (4, 8, ...) and exit")
    ap.add_argument("--dump", action="store_true", help="keep every request's reply in the JSON")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    if args.compare_abba:
        import abba_verdict
        return abba_verdict.main(args.compare_abba.split(","))
    if args.real_gate:
        if args.sampling == "greedy":
            ap.error("--real-gate uses the pack's sampling")
        args.sampling = "pack"
        for k, v in GATE_FROZEN.items():
            if getattr(args, k) not in (None, v):
                ap.error(f"--real-gate is frozen: --{k.replace('_', '-')} is {v}")
            setattr(args, k, v)
    for k, v in (("levels", "1,10,16,32,64"), ("system_tokens", 900), ("blob_tokens", 400), ("max_tokens", 160), ("compactors", 0), ("tasks", 2)):
        if getattr(args, k) is None:
            setattr(args, k, v)
    args.base_url = args.base_url.rstrip("/")
    args.extra = json.loads(args.extra)
    args.model = args.model or discover_model(args.base_url)
    if args.real_gate:
        if reserved := sorted(RESERVED_EXTRA & set(args.extra)):
            ap.error(f"--real-gate is frozen: --extra cannot set {', '.join(reserved)}")
        rep = run_gate(args)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(rep, fh, indent=1)
        shown = ("verdict", "void_reasons", "fail_reasons", "ctx_mean", "ctx_max", "quality", "windows", "counters")
        print(json.dumps({k: rep[k] for k in shown}, indent=1), flush=True)
        return 0 if rep["verdict"] == "PASS" else 3 if rep["verdict"] == "VOID" else 1
    rows = []
    print(" ".join(COLS), flush=True)
    for n in [int(x) for x in args.levels.split(",") if x]:
        rows.append(run_level(args, n))
        print(" ".join(str(rows[-1][c]) for c in COLS), *rows[-1]["errors"], flush=True)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(rows, fh)
    return 1 if any(r["failed"] for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
