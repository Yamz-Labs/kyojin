#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Served steady-state decode wall per token at N users (stdlib client, ignore_eos), to compare with the device time per token.

N streams of --max-tokens each; per-token arrival times are recorded; the steady window is the span where all N streams are decoding
(after the last first-token, before the first finish). Prints wall ms per token (median inter-token gap per user, trimmed to the window),
and the /v1/stats delta over the run (batch_plain_rounds, t_batch_plain_s) so the engine-side round time can be read next to the wall.

usage: python tools/host_gap.py --base-url http://127.0.0.1:8981 --users 1,8 --max-tokens 300 [--json-out f.json]
"""
from __future__ import annotations

import argparse, concurrent.futures, json, statistics, time, urllib.request

WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()


def stream(base, model, uid, max_tokens, temp=0.0):
    prompt = "Write a very long story about " + " ".join(WORDS[(uid + i) % len(WORDS)] for i in range(6)) + ". Keep going without stopping."
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": temp, "top_p": 0.95 if temp > 0 else 1.0, "top_k": 20 if temp > 0 else 0, "stream": True,
            "ignore_eos": True}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    ts = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            try:
                d = json.loads(line[5:])
            except ValueError:
                continue
            ch = (d.get("choices") or [{}])[0]
            dl = ch.get("delta") or {}
            if dl.get("content") or dl.get("reasoning_content"):
                ts.append(time.perf_counter())
    return ts


def stats(base):
    try:
        return json.load(urllib.request.urlopen(base + "/v1/stats", timeout=10))
    except Exception:
        return {}


def run(base, model, n, max_tokens, temp=0.0):
    s0 = stats(base)
    with concurrent.futures.ThreadPoolExecutor(n) as ex:
        res = list(ex.map(lambda u: stream(base, model, u, max_tokens, temp), range(n)))
    s1 = stats(base)
    lo = max(t[0] for t in res if t)
    hi = min(t[-1] for t in res if t)
    gaps, toks = [], 0
    for t in res:
        w = [x for x in t if lo <= x <= hi]
        toks += max(0, len(w) - 1)
        gaps += [b - a for a, b in zip(w, w[1:])]
    span = hi - lo
    out = {"users": n, "window_s": round(span, 2), "tokens_in_window": toks,
           "wall_ms_per_user_token": round(statistics.median(gaps) * 1e3, 2) if gaps else None,
           "wall_ms_mean": round(span / max(1, toks / n) * 1e3, 2) if toks else None,
           "agg_tok_s": round(toks / span, 1) if span > 0 else None}
    r = s1.get("batch_plain_rounds", 0) - s0.get("batch_plain_rounds", 0)
    if r > 0:
        out["engine_plain_round_ms"] = round((s1["t_batch_plain_s"] - s0.get("t_batch_plain_s", 0)) / r * 1e3, 2)
        out["plain_rounds"] = r
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--users", default="1,8")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    model = json.load(urllib.request.urlopen(a.base_url + "/v1/models"))["data"][0]["id"]
    rows = []
    for n in [int(x) for x in a.users.split(",")]:
        rows.append(run(a.base_url, model, n, a.max_tokens, a.temperature))
        print(json.dumps(rows[-1]), flush=True)
    if a.json_out:
        json.dump(rows, open(a.json_out, "w"), indent=1)
