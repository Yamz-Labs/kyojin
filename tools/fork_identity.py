#!/usr/bin/env python
"""Fork correctness: N users fork one long prefix that holds N secret keys, each asks for its own key; every fork must return its own key (state sharing
across forks never leaks) and user 0's text is compared with its cold (first request) text. Any running kyojin_core server."""
import argparse, json, sys, threading, urllib.request


def comp(base, model, prompt, n):
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": n, "temperature": 0}).encode()
    r = urllib.request.Request(base + "/v1/completions", body, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))["choices"][0]["text"]


def line(k):
    return f"Entry {k}: the quick brown fox number {k * 7919 % 10007} jumps over the lazy dog near gate {k % 97}.\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="m")
    ap.add_argument("--lines", type=int, default=1300)
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=12)
    a = ap.parse_args()
    keys = [str(10000 + i * 977) for i in range(a.users)]
    mid = a.lines // 2
    prefix = "".join(line(k) + (f"The secret key of user {i} is {keys[i]}.\n" if k == mid + i else "") for k in range(a.lines) for i in [k - mid] if True) if False else ""
    for k in range(a.lines):
        prefix += line(k)
        if k == mid:
            prefix += "".join(f"The secret key of user {i} is {keys[i]}.\n" for i in range(a.users))
    tail = lambda i: f"Question: what is the secret key of user {i}? Answer: The secret key of user {i} is"
    ref = {i: comp(a.base, a.model, prefix + tail(i), a.tokens) for i in (0,)}             # cold: the first request this server sees
    bad = 0
    for rnd in range(3):                                                    # round 0: forks learn their point; 1, 2: forks of forks (entries + drafter states exist)
        out = {}
        def go(i):
            out[i] = comp(a.base, a.model, prefix + tail(i), a.tokens)
        th = [threading.Thread(target=go, args=(i,)) for i in range(a.users)]
        [t.start() for t in th]; [t.join() for t in th]
        ok = [keys[i] in out[i] for i in range(a.users)]
        print(f"round {rnd}: right key {sum(ok)}/{a.users}; user 0 == cold: {out[0] == ref[0]}; sample {out[1]!r}")
        bad += a.users - sum(ok)
    print("IDENTICAL" if not bad else "WRONG")
    sys.exit(1 if bad else 0)


main()
