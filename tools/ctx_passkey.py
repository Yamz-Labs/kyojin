#!/usr/bin/env python3
"""ctx_passkey: long-context pass-key check against a RUNNING OpenAI-compatible server (stdlib only).
    python3 tools/ctx_passkey.py --base http://127.0.0.1:8080 --tokens 450000 [--depths 0.05,0.5,0.95] [--tok-per-line 14]
One request per depth: a ~--tokens filler (numbered lines) with `The pass key is NNNNNN.` at that depth, then the question. Prints prompt_tokens,
prefill+decode seconds, hit/miss per depth and `PASSKEY <hits>/<n>`; exit 0 only on 100%."""
import argparse, json, random, sys, time, urllib.request


def ask(base, model, prompt, max_tokens, timeout):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "top_k": 0, "seed": 0}
    r = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=timeout) as f:
            d = json.load(f)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read()[:300]!r}")
    return d["choices"][0]["text"], d.get("usage", {}), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default=None)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--depths", default="0.05,0.5,0.95")
    ap.add_argument("--tok-per-line", type=float, default=14.0, help="tokens of one filler line (calibrate: usage.prompt_tokens / lines)")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.model is None:
        with urllib.request.urlopen(a.base + "/v1/models", timeout=30) as f:
            a.model = json.load(f)["data"][0]["id"]
    rng = random.Random(a.seed)
    lines = max(8, int(a.tokens / a.tok_per_line))
    hits = 0
    ds = [float(x) for x in a.depths.split(",")]
    for d in ds:
        key = "%06d" % rng.randrange(10**6)
        at = min(lines - 1, int(d * lines))
        body = [f"Note {i}: the {['red', 'blue', 'green', 'grey'][i % 4]} box number {i * 7 % 1013} stays in room {i % 97}." for i in range(lines)]
        body[at] = f"The pass key is {key}. Remember it."
        prompt = "\n".join(body) + "\n\nQuestion: what is the pass key? Answer with the 6 digits only.\nAnswer: The pass key is"
        txt, u, dt = ask(a.base, a.model, prompt, a.max_tokens, a.timeout)
        ok = key in txt.replace(" ", "")
        hits += ok
        print(f"depth {d:.2f} key {key} prompt_tokens {u.get('prompt_tokens')} {dt:.0f}s {'HIT' if ok else 'MISS'} reply {txt.strip()[:40]!r}", flush=True)
    print(f"PASSKEY {hits}/{len(ds)}")
    sys.exit(0 if hits == len(ds) else 1)


main()
