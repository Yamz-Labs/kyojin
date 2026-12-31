#!/usr/bin/env python3
"""pf_repeat: N cold (salted, never cached) prefills of ~T tokens against one OpenAI-compatible server, wall time of each (max_tokens=1).
Shows first-hit cost (kernel / GEMM tuning of a new shape) vs steady prefill tok/s: python3 tools/pf_repeat.py --port 8931 --model m --T 8192,32768,32768,32768"""
import argparse, json, random, time, urllib.request

W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", default="m")
ap.add_argument("--T", default="8192,8192,32768,32768,32768", help="comma list of prompt sizes in words (~1 token each)")
a = ap.parse_args()
for i, t in enumerate(int(x) for x in a.T.split(",")):
    rng = random.Random(1000 + i * 7 + t)
    prompt = f"[salt {rng.random()}] " + " ".join(rng.choice(W) for _ in range(t))
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/completions", json.dumps({"model": a.model, "prompt": prompt, "max_tokens": 1, "temperature": 0}).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    dt = time.time() - t0
    n = r.get("usage", {}).get("prompt_tokens", t)
    print(f"PF {i} words={t} prompt_tokens={n} {dt:.2f} s = {n / dt:.0f} tok/s", flush=True)
