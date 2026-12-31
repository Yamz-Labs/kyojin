#!/usr/bin/env python
"""Served decode A/B on ONE warm server: greedy 64-token streams of the same prompt with X-Kyojin-Flags arm A / arm B, per context size.
  python tools/dec_ab.py http://127.0.0.1:PORT MODEL words[,words...] 'KYOJIN_HIP_GRAPH=0' 'KYOJIN_HIP_GRAPH=1'
prints dec tok/s (first token -> last token) and whether the two arms' texts are identical."""
import json, random, sys, time, urllib.request

W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
base, model, sizes, fa, fb = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(",")], sys.argv[4], sys.argv[5]


def run(words, flags):
    rng = random.Random(4242 + words)
    p = "Remember the code word BANANA-" + str(rng.randint(100, 999)) + ". " + " ".join(rng.choice(W) for _ in range(words)) + "\nQuestion: what was the code word? Answer:"
    r = urllib.request.Request(base + "/v1/completions", json.dumps({"model": model, "prompt": p, "max_tokens": 64, "temperature": 0, "stream": True}).encode(),
                               {"Content-Type": "application/json", "X-Kyojin-Flags": flags.replace("+", ",")})
    t0, ts, txt = time.time(), [], ""
    with urllib.request.urlopen(r, timeout=3000) as f:
        for line in f:
            line = line.decode().strip()
            if line.startswith("data:") and "[DONE]" not in line:
                c = json.loads(line[5:])["choices"][0].get("text") or ""
                if c:
                    ts.append(time.time()); txt += c
    n = len(ts)
    return txt, (n - 1) / (ts[-1] - ts[0]) if n > 1 else 0.0, ts[0] - t0, n


for w in sizes:
    out = {}
    for name, fl in (("A", fa), ("B", fb), ("A", fa), ("B", fb)) if w <= 20000 else (("A", fa), ("B", fb)):
        txt, tps, ttft, n = run(w, fl)
        out.setdefault(name, []).append(txt)
        print(f"words={w} arm {name} [{fl}] dec {tps:.2f} tok/s ({n} tok) ttft {ttft:.1f}s", flush=True)
    a, b = out["A"][0], out["B"][0]
    print(f"words={w} first differing char {next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)} of {len(a)}/{len(b)}; A={a[:80]!r} B={b[:80]!r}", flush=True)
    print(f"words={w} IDENTICAL A==B: {len(set(out['A'] + out['B'])) == 1}", flush=True)
