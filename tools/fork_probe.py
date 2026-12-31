#!/usr/bin/env python
"""Fork probe: N users on ONE cached long prefix (each with its own short distinct tail).
Fills the prefix with one request, then fires N concurrent requests; reports per user queue / ttft / decode tok/s and the steady batched
decode (aggregate tok/s while all users decode). Works against any running kyojin_core server (OpenAI /v1/completions, streaming)."""
import argparse, json, threading, time, urllib.request


def req(base, model, prompt, n, out, i):
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": n, "temperature": 0, "stream": True,
                       "ignore_eos": True}).encode()
    r = urllib.request.Request(base + "/v1/completions", body, {"Content-Type": "application/json"})
    t0 = time.perf_counter(); first = None; stamps = []
    with urllib.request.urlopen(r, timeout=3600) as f:
        for line in f:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("choices") and d["choices"][0].get("text"):
                now = time.perf_counter()
                first = first or now
                stamps.append(now)
    out[i] = {"t0": t0, "first": first, "stamps": stamps, "end": time.perf_counter()}


def line(k):
    return f"Entry {k}: the quick brown fox number {k * 7919 % 10007} jumps over the lazy dog near gate {k % 97}.\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="m")
    ap.add_argument("--lines", type=int, default=2000, help="prefix size in lines (~25 tokens each)")
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()
    prefix = "".join(line(k) for k in range(a.lines))
    o = {}
    t = time.perf_counter(); req(a.base, a.model, prefix + "Summary:", 1, o, 0)
    print(f"fill: {time.perf_counter() - t:.1f}s")
    t = time.perf_counter(); req(a.base, a.model, prefix + "Summary:", a.tokens, o, 0)   # solo fork reference
    s = o[0]; solo = {"ttft": s["first"] - s["t0"], "dec": (len(s["stamps"]) - 1) / max(s["end"] - s["first"], 1e-9)}
    print(f"solo: ttft {solo['ttft']:.2f}s dec {solo['dec']:.1f} tok/s")
    for rnd in range(a.rounds):                                    # round 0 pays the one-time lane pool build; later rounds are the warm serving state
        o = {}
        th = [threading.Thread(target=req, args=(a.base, a.model, prefix + f"User {i + 100 * rnd} asks about item {i * 13}:", a.tokens, o, i)) for i in range(a.users)]
        T0 = time.perf_counter()
        for x in th: x.start()
        for x in th: x.join()
        wall = time.perf_counter() - T0
        res = []
        for i in range(a.users):
            r = o[i]
            res.append({"ttft": r["first"] - T0, "dec": (len(r["stamps"]) - 1) / max(r["end"] - r["first"], 1e-9), "n": len(r["stamps"])})
        allfirst = max(r["first"] for r in o.values()); allend = min(r["end"] for r in o.values())
        toks_overlap = sum(sum(1 for s in r["stamps"] if allfirst <= s <= allend) for r in o.values())
        steady = toks_overlap / max(allend - allfirst, 1e-9) if allend > allfirst else 0.0
        ttfts = sorted(r["ttft"] for r in res)
        print(f"round {rnd} users {a.users}: wall {wall:.1f}s ttft first {ttfts[0]:.2f} last {ttfts[-1]:.2f} (x{ttfts[-1] / max(ttfts[0], 1e-9):.2f}) "
              f"per-user dec {[round(r['dec'], 1) for r in res]} steady agg {steady:.1f} tok/s")
        if a.json_out:
            json.dump({"solo": solo, "users": res, "wall": wall, "steady_agg": steady}, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
