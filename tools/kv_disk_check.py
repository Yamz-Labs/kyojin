#!/usr/bin/env python3
"""Disk KV tier restart check against a RUNNING server (engine/kv_disk.py; V2 port of the V1 tools/kvdisk_check.py idea, over HTTP).

One deterministic prompt of about --tokens tokens (fixed text, counted with /v1/tokenize), sent as a /v1/completions request with explicit
sampling (temperature 0, top_p 1, top_k 0: no generation_config default applies). Prints one JSON line: prompt tokens, cached_tokens,
prompt_per_second, wall seconds, the completion text and its sha. With --expect FILE (the JSON line of an earlier run) it also checks that
the text is the same and, with --expect-cached, that the server reused a prefix (cached_tokens > 0); exit 1 otherwise.

Typical use (one pack, one tier directory D):
  serve --kv-disk D ...            kv_disk_check.py --tokens 32768 > cold.json          # first request: full prefill, checkpoint written after it
  (stop the server, start it again with the same flags)
  serve --kv-disk D ...            kv_disk_check.py --tokens 32768 --expect cold.json --expect-cached > warm.json
  serve --no-kv-disk ...           kv_disk_check.py --tokens 32768 > off.json           # prefill cost of the tier: compare off vs cold prompt_per_second
  du -sh D                                                                              # bytes on disk for the prompt

usage: kv_disk_check.py [--url http://127.0.0.1:8080] [--tokens 8192] [--max-tokens 32] [--seed 0] [--expect FILE] [--expect-cached] [--piece 8192]"""
import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{url}: HTTP {e.code}: {e.read()[:300]!r}") from None


def prompt_of(url, tokens, seed):
    """a fixed pseudo-text of at most `tokens` tokens (as close as whole lines allow), counted by the server's /v1/tokenize"""
    rng = random.Random(seed)
    words = [f"{rng.choice(['alpha', 'beta', 'gamma', 'delta', 'omega', 'sigma'])}{rng.randrange(10 ** 6)}" for _ in range(8)]
    lines = [" ".join(rng.sample(words, len(words))) + f" {rng.randrange(10 ** 6)}.\n" for _ in range(64)]
    count = lambda t: int(post(url + "/v1/tokenize", {"prompt": t})["count"])
    per = max(1.0, count("".join(lines)) / len(lines))
    k = max(1, int(tokens / per))
    while len(lines) < k:
        lines.append(" ".join(rng.sample(words, len(words))) + f" {rng.randrange(10 ** 6)}.\n")
    text = "".join(lines[:k])
    n = count(text)
    while n > tokens and k > 1:
        k -= max(1, int((n - tokens) / per))
        text = "".join(lines[:k])
        n = count(text)
    return text, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect", help="JSON line of an earlier run: the text must match")
    ap.add_argument("--expect-cached", action="store_true", help="fail unless the restart reused the disk tier (cached_tokens > 0, or >= the "
                    "deepest piece-aligned prefix with --piece)")
    ap.add_argument("--piece", type=int, default=0, help="checkpoint alignment of the engine (MLX: the prompt piece, 8192 under CED): the expected "
                    "cached prefix is floor((prompt_tokens - 1) / piece) * piece; a prompt below one piece has no checkpoint by design (passes, noted)")
    a = ap.parse_args()
    text, n = prompt_of(a.url, a.tokens, a.seed)
    t0 = time.perf_counter()
    out = post(a.url + "/v1/completions", {"prompt": text, "max_tokens": a.max_tokens, "temperature": 0, "top_p": 1, "top_k": 0, "stream": False})
    wall = time.perf_counter() - t0
    comp = out["choices"][0]["text"]
    u = out.get("usage") or {}
    res = {"prompt_tokens": u.get("prompt_tokens", n), "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
           "prompt_per_second": (out.get("timings") or {}).get("prompt_per_second"), "wall_s": round(wall, 3),
           "text_sha": hashlib.sha256(comp.encode()).hexdigest()[:16], "text": comp}
    if a.piece > 0:
        res["expected_cached"] = (res["prompt_tokens"] - 1) // a.piece * a.piece
    print(json.dumps(res))
    bad = []
    if a.expect:
        ref = json.loads(open(a.expect).read().strip().splitlines()[-1])
        if ref["text"] != comp:
            bad.append(f"text differs from {a.expect}: {ref['text_sha']} vs {res['text_sha']}")
    if a.expect_cached and a.piece > 0:
        want = res["expected_cached"]
        if want == 0:
            print(f"NOTE: {res['prompt_tokens']} prompt tokens are below one piece of {a.piece}: no checkpoint exists by design", file=sys.stderr)
        elif res["cached_tokens"] < want:
            bad.append(f"cached_tokens {res['cached_tokens']} < {want} (the deepest {a.piece}-aligned prefix): the disk tier did not serve it")
    elif a.expect_cached and not res["cached_tokens"]:
        bad.append("cached_tokens == 0: the disk tier did not serve this prompt")
    for b in bad:
        print("FAIL:", b, file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
