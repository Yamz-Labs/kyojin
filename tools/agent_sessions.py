#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Agentic multi-session benchmark against a running OpenAI-compatible server (stdlib only).

N sessions at once. All share one long system prompt and one tool list. A chat session is 4 requests: tool call, tool result (short to long)
-> answer, tool call, tool result -> answer. Every 8th session is a context compaction instead: one long history, a long summary, which must
keep the pass key. Every reply is checked (tool name and argument, exact answer, key).

    python3 tools/agent_sessions.py --base-url http://127.0.0.1:8080 -n 1,10,32,64 [--server-pid PID] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_bench as AB  # noqa: E402
import matrix_bench as MB  # noqa: E402  (its prose corpus: word salad in a system prompt derails a model's replies)

TOOLS = [
    {"type": "function", "function": {"name": "read_ledger", "description": "Read one integer entry of the ledger.", "parameters": {
        "type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command.", "parameters": {
        "type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "number"}}, "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "list_tasks", "description": "List the open tasks.", "parameters": {"type": "object", "properties": {}}}},
]
COMPACT_EVERY = 8
# tokens of log noise in the two tool results of a chat session, by session
LOG_SIZES = ((60, 60), (400, 120), (1200, 300), (120, 800))


def log_noise(rng: random.Random, tokens: int) -> str:
    """about `tokens` tokens of tool output that hold no ledger value"""
    return "\n".join(f"worker {rng.randrange(10, 99)} checked queue {rng.choice(AB._PREFIX_WORDS)}: ok" for _ in range(max(1, tokens // 11)))


def percentile(xs, p):
    return AB.percentile([x for x in xs if x is not None], p)


class Run:
    def __init__(self, a, system: str):
        self.a, self.system, self.rows, self.lock = a, system, [], threading.Lock()

    def ask(self, sid: int, kind: str, turn: int, messages: list, max_tokens: int, check, tools=True) -> dict:
        extra = {"reasoning_effort": self.a.reasoning_effort} if self.a.reasoning_effort else {}
        if tools:
            extra["tools"] = TOOLS
        r = AB.stream_chat_completion(self.a.base_url, self.a.model, messages, max_tokens=max_tokens, temperature=0.0, timeout=self.a.timeout,
                                      extra=extra)
        ok = r["error"] is None and check(r)
        row = {k: r[k] for k in ("ttft_s", "total_s", "decode_tok_s", "prompt_tokens", "completion_tokens", "cached_tokens", "finish_reason", "error")}
        row.update(sid=sid, kind=kind, turn=turn, ok=ok, end=time.perf_counter())
        t = r["chunk_t"]
        row["gap_max_s"] = max((b - x for x, b in zip(t, t[1:])), default=0.0)
        if not ok:
            row["reply"] = (r["content"][-200:], r["tool_calls"])
        with self.lock:
            self.rows.append(row)
        return r

    def chat(self, sid: int, salt: int):
        rng = random.Random(salt * 100_003 + sid)
        sizes = LOG_SIZES[sid % len(LOG_SIZES)]
        keys = [f"NODE_{salt}_{sid}_{c}" for c in "AB"]
        values = [rng.randint(100, 899) for _ in keys]
        msgs = [{"role": "system", "content": self.system}]
        for i, (key, value) in enumerate(zip(keys[:self.a.rounds], values)):
            ask = (f"Read the ledger entry {key} with the read_ledger tool, then report its value." if i == 0 else
                   f"Now read {key} the same way, then report the sum of the two values.")
            msgs.append({"role": "user", "content": ask})

            def good_call(r, key=key):
                c = r["tool_calls"]
                try:
                    return len(c) == 1 and c[0]["function"]["name"] == "read_ledger" and json.loads(c[0]["function"]["arguments"])["key"] == key
                except (ValueError, KeyError, TypeError):
                    return False
            r = self.ask(sid, "call", 2 * i + 1, msgs, self.a.max_tokens, good_call)
            if r["error"] is not None:
                return
            calls = r["tool_calls"]
            if not calls:                    # a wrong reply is counted; the session goes on with the call it should have made
                calls = [{"id": "call_0", "type": "function", "function": {"name": "read_ledger", "arguments": json.dumps({"key": key})}}]
            msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
            for n, c in enumerate(calls):
                msgs.append({"role": "tool", "tool_call_id": c["id"] or f"call_{n}",
                             "content": f"{log_noise(rng, sizes[i])}\n{key} = {value}"})
            want = sum(values[: i + 1])
            r = self.ask(sid, "answer", 2 * i + 2, msgs, self.a.max_tokens, lambda r, w=want: AB.extract_answer(r["content"]) == w)
            if r["error"] is not None:
                return
            msgs.append({"role": "assistant", "content": r["content"]})

    def compaction(self, sid: int, salt: int):
        rng = random.Random(salt * 100_003 + sid)
        key = str(rng.randint(100000, 999999))
        steps = [f"Step {i}: opened module {rng.choice(AB._PREFIX_WORDS)}{rng.randrange(10, 99)}, ran its checks, all green." for i in range(self.a.history_tokens // 20)]
        steps.insert(len(steps) // 3, f"The release pass key is {key}. It must survive any summary.")
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": "Work log of this session so far:\n" + "\n".join(steps) +
                 "\n\nContext is nearly full. Write the compaction summary now: about 150 words, and quote the release pass key exactly. No tools."}]
        self.ask(sid, "compact", 1, msgs, self.a.compact_tokens, lambda r: key in r["content"])


class Ram(threading.Thread):
    """peak of the system's wired memory and of the server's RSS, sampled twice a second"""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.stop, self.wired, self.rss = pid, threading.Event(), 0.0, 0.0

    def run(self):
        while not self.stop.wait(0.5):
            try:
                if sys.platform == "darwin":
                    v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines()
                    page = int(v[0].split("page size of ")[1].split()[0])
                    wired = next(int(x.split()[-1].strip(".")) for x in v if x.startswith("Pages wired"))
                    self.wired = max(self.wired, wired * page / 2**30)
                if self.pid:
                    out = subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True).stdout.strip()
                    self.rss = max(self.rss, int(out or 0) / 2**20)
            except (OSError, ValueError, IndexError, StopIteration):
                pass


def system_prompt(a, salt: int) -> str:
    return ("Reference handbook:\n" + MB.Haystack(seed=salt, include_passkey=False).prefix(int(a.system_tokens * 4.2)) +
            "\n\nYou are a coding agent. Use a tool when the user asks for data you do not have. Once a tool has returned, reply in one short "
            "sentence and end with the exact line `ANSWER: <integer>`.")


def reread(rows: list) -> list:
    """prompt tokens each follow-up turn of a chat session had to read again (prompt - cached)"""
    return [r["prompt_tokens"] - (r["cached_tokens"] or 0) for r in rows if r["kind"] != "compact" and r["turn"] > 1 and r["prompt_tokens"]]


def run_pause(a, salt: int, decoders: int, compactors: int) -> dict:
    """`decoders` sessions stream a long reply; once all of them stream, `compactors` sessions submit a compaction. The pause is the
    longest gap between two deltas of a decoder while a compaction is being served, next to the same before."""
    run = Run(a, system_prompt(a, salt))
    out, t_c = {}, [0.0, 0.0]

    def decode(sid):
        msgs = [{"role": "system", "content": run.system},
                {"role": "user", "content": f"No tools. Write a long, detailed story about ledger clerk number {sid}, at least 1500 words."}]
        r = AB.stream_chat_completion(a.base_url, a.model, msgs, max_tokens=a.pause_tokens, temperature=0.0, timeout=a.timeout,
                                      extra={"reasoning_effort": a.reasoning_effort} if a.reasoning_effort else {}, live=live[sid])
        out[sid] = r

    live = [[] for _ in range(decoders)]
    ts = [threading.Thread(target=decode, args=(s,), daemon=True) for s in range(decoders)]
    for t in ts:
        t.start()
    end = time.time() + a.timeout
    while not all(len(x) >= 20 for x in live) and time.time() < end:
        time.sleep(0.05)
    t_c[0] = time.perf_counter()
    cs = [threading.Thread(target=run.compaction, args=(decoders + i, salt), daemon=True) for i in range(compactors)]
    for t in cs:
        t.start()
    for t in cs:
        t.join()
    t_c[1] = time.perf_counter()
    for t in ts:
        t.join()

    def gaps(lo, hi):
        g = []
        for r in out.values():
            t = r["chunk_t"]
            g += [b - x for x, b in zip(t, t[1:]) if b > lo and x < hi]
        return g

    during, before = gaps(*t_c), gaps(0.0, t_c[0])
    comp = [r for r in run.rows if r["kind"] == "compact"]
    return {"decoders": decoders, "compactors": compactors, "compaction_wall_s": round(t_c[1] - t_c[0], 2),
            "pause_max_ms": round(1000 * max(during, default=0.0)), "pause_p99_ms": round(1000 * (percentile(during, 99) or 0.0)),
            "gap_p50_ms_during": round(1000 * (percentile(during, 50) or 0.0)), "gap_p50_ms_before": round(1000 * (percentile(before, 50) or 0.0)),
            "deltas_during": len(during), "compact_ok": [sum(r["ok"] for r in comp), len(comp)],
            "compact_ttft_s": [round(r["ttft_s"] or 0.0, 2) for r in comp], "compact_prompt_cached": [[r["prompt_tokens"], r["cached_tokens"]] for r in comp],
            "failed": sum(r["error"] is not None for r in out.values()) + sum(r["error"] is not None for r in comp)}


def run_level(a, n: int, salt: int) -> dict:
    run = Run(a, system_prompt(a, salt))
    threads = []
    for sid in range(n):
        compact = sid % COMPACT_EVERY == COMPACT_EVERY - 1
        threads.append(threading.Thread(target=run.compaction if compact else run.chat, args=(sid, salt), daemon=True))
    ram = Ram(a.server_pid)
    ram.start()
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    ram.stop.set()
    rows = run.rows
    tokens = sum(r["completion_tokens"] for r in rows)
    ttft = [r["ttft_s"] for r in rows]
    rate = lambda kind: (sum(r["ok"] for r in rows if r["kind"] == kind), sum(r["kind"] == kind for r in rows))  # noqa: E731
    compactions = sum(1 for sid in range(n) if sid % COMPACT_EVERY == COMPACT_EVERY - 1)
    expected = 2 * a.rounds * (n - compactions) + compactions
    s = {"sessions": n, "wall_s": round(wall, 2), "requests": len(rows), "failed": expected - sum(r["error"] is None for r in rows),
         "tokens": tokens, "agg_tok_s": round(tokens / wall, 1), "user_tok_s_p50": percentile([r["decode_tok_s"] for r in rows], 50),
         "ttft_p50_s": percentile(ttft, 50), "ttft_p99_s": percentile(ttft, 99), "ttft_max_s": percentile(ttft, 100),
         "calls_ok": rate("call"), "answers_ok": rate("answer"), "compact_ok": rate("compact"),
         "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows), "cached_tokens": sum(r["cached_tokens"] or 0 for r in rows),
         "reread_p50": percentile(reread(rows), 50), "reread_max": max(reread(rows), default=None),
         "user_tok_s_wall_p50": percentile([r["completion_tokens"] / r["total_s"] for r in rows], 50),
         "wired_gib": round(ram.wired, 1), "server_rss_gib": round(ram.rss, 1)}
    s = {k: round(v, 2) if isinstance(v, float) else v for k, v in s.items()}
    return {"summary": s, "rows": rows}


def line(s: dict) -> str:
    fmt = lambda p: f"{p[0]}/{p[1]}"  # noqa: E731
    return (f"N={s['sessions']:3d} wall {s['wall_s']:6.1f} s  agg {s['agg_tok_s']:6.1f} tok/s  user p50 {s['user_tok_s_p50'] or 0:5.1f}  "
            f"ttft p50/p99/max {s['ttft_p50_s']}/{s['ttft_p99_s']}/{s['ttft_max_s']} s  failed {s['failed']}  calls {fmt(s['calls_ok'])} "
            f"answers {fmt(s['answers_ok'])} compact {fmt(s['compact_ok'])}  cached {s['cached_tokens']}/{s['prompt_tokens']}  "
            f"reread p50/max {s['reread_p50']}/{s['reread_max']}  wired {s['wired_gib']} rss {s['server_rss_gib']} GiB")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    A = ap.add_argument
    A("--base-url", default="http://127.0.0.1:8080")
    A("--model", default=None)
    A("-n", "--sessions", default="1,10,32,64")
    A("--system-tokens", type=int, default=4000)
    A("--history-tokens", type=int, default=6000, help="history of a compaction session")
    A("--max-tokens", type=int, default=768)
    A("--compact-tokens", type=int, default=768)
    A("--reasoning-effort", default="low", help="'' = the server's default")
    A("--seed", type=int, default=7)
    A("--timeout", type=float, default=600.0)
    A("--server-pid", type=int, default=0)
    A("--json", default=None)
    A("--rounds", type=int, default=2, choices=(1, 2), help="tool call + answer pairs per chat session (1 = a short check)")
    A("--pause", default="", help="'D,C': after the levels, D streaming sessions + C compactions; report the decode pause")
    A("--pause-tokens", type=int, default=600)
    return ap


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    a.model = a.model or AB.discover_model(a.base_url)
    out, bad = [], 0
    for n in AB.parse_concurrency_list(a.sessions) if a.sessions else []:
        got = run_level(a, n, a.seed + n)              # its own system prompt per level: a level never starts warm from the one before
        out.append(got)
        print(line(got["summary"]), flush=True)
        bad += got["summary"]["failed"]
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(out, fh, indent=1)
    if a.pause:
        got = run_pause(a, a.seed + 1000, *(int(x) for x in a.pause.split(",")))
        print("pause " + json.dumps(got), flush=True)
        bad += got["failed"]
        if a.json:
            with open(a.json, "w") as fh:
                json.dump([*out, {"pause": got}], fh, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
