#!/usr/bin/env python3
"""spec_agree: does speculative decoding change the tokens? Greedy, 128 new tokens, 4 prompts (code / prose / chat / long), collected once on a
server with speculation on and once on the same pack served with KYOJIN_SPEC=0, then compared (V1 parity row F16: spec on by default, same tokens
as plain). The verdict is only a number when the two runs really differ in mode: every spec reply must report drafts (timings.draft_n > 0) and
every plain reply none; otherwise the comparison says 'unverified' and why.

    python3 tools/spec_agree.py collect --base http://127.0.0.1:8433 --out spec.json          # server with speculation on (the default)
    python3 tools/spec_agree.py collect --base http://127.0.0.1:8433 --out plain.json         # the same pack restarted with KYOJIN_SPEC=0
    python3 tools/spec_agree.py compare spec.json plain.json [--json]

A runtime flip through /admin/flags is NOT a plain run on the torch engines (the session decoder is built once): restart the server.
Every request sends temperature 0, top_p 1, top_k 0, min_p 0, seed 0. Standard library only."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

SCHEMA = "spec_agree/1"
TOKENS = 128
GREEDY = {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0, "seed": 0}
CODE = ("def merge_intervals(intervals):\n    \"\"\"Merge overlapping [start, end] intervals and return them sorted.\"\"\"\n")
PROSE = ("The lighthouse keeper had kept the same routine for thirty-one years. Every evening at dusk he climbed the hundred and twelve steps, "
         "wiped the great lens, and wrote the weather in a leather book. On the night the storm came,")
CHAT = "Explain in a short paragraph why the sky is blue, then give one everyday example of the same effect."
COLORS = ("red", "green", "blue", "amber", "violet", "silver", "orange", "teal", "black", "white", "gold", "pink")


def long_prompt(tokens: int) -> str:
    """~tokens tokens of distinct numbered facts (deterministic), then a question about one of them"""
    lines, i = [], 0
    while sum(len(x) for x in lines) < tokens * 4:                     # ~4 characters per token
        lines.append(f"Record {i}: crate {(i * 7919) % 10007} in hall {i % 37} holds {(i * 31) % 997} {COLORS[(i * 5) % len(COLORS)]} lamps.\n")
        i += 1
    k = i // 2
    return ("".join(lines) + f"\nQuestion: how many lamps, and of which color, does the crate of record {k} hold? Answer, then list the three records "
            "before it.\nAnswer:")


def prompts(long_tokens: int) -> list:
    return [("code", "completions", CODE), ("prose", "completions", PROSE), ("chat", "chat", CHAT), ("long", "completions", long_prompt(long_tokens))]


def post(url: str, body: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:                                # keep the server's reason (context exceeded, bad key, ...)
        raise ValueError(f"HTTP {e.code} on {url.rsplit('/', 2)[-1]}: {e.read()[:300].decode('utf-8', 'replace')}") from None


def model_of(base: str) -> str:
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        return json.loads(r.read())["data"][0]["id"]


def collect(base: str, model: str | None = None, tokens: int = TOKENS, long_tokens: int = 6000, timeout: float = 1800.0) -> dict:
    base = base.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    model = model or model_of(base)
    out = []
    for name, api, text in prompts(long_tokens):
        body = {"model": model, "max_tokens": tokens, "stream": False, **GREEDY}
        if api == "chat":
            j = post(base + "/v1/chat/completions", {**body, "messages": [{"role": "user", "content": text}]}, timeout)
            m = j["choices"][0]["message"]
            reply = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")       # both channels must agree
        else:
            j = post(base + "/v1/completions", {**body, "prompt": text}, timeout)
            reply = j["choices"][0]["text"]
        tm = j.get("timings") or {}
        out.append({"prompt": name, "text": reply, "completion_tokens": (j.get("usage") or {}).get("completion_tokens"),
                    "finish": j["choices"][0].get("finish_reason"), "draft_n": tm.get("draft_n") or 0, "tau": tm.get("tau")})
    return {"schema": SCHEMA, "model": model, "tokens": tokens, "replies": out}


def compare(spec: dict, plain: dict) -> dict:
    """-> {identical, of, verified, why, per_prompt}; identical counts prompts whose replies are equal (text and token count)"""
    a = {r["prompt"]: r for r in spec["replies"]}
    b = {r["prompt"]: r for r in plain["replies"]}
    rows, why = [], []
    for name in a:
        if name not in b:
            why.append(f"{name}: no plain reply")
            continue
        x, y = a[name], b[name]
        n = 0
        while n < min(len(x["text"]), len(y["text"])) and x["text"][n] == y["text"][n]:
            n += 1
        same = x["text"] == y["text"] and x.get("completion_tokens") == y.get("completion_tokens")
        rows.append({"prompt": name, "identical": same, "common_prefix_chars": n, "chars": [len(x["text"]), len(y["text"])],
                     "tokens": [x.get("completion_tokens"), y.get("completion_tokens")], "draft_n": [x.get("draft_n"), y.get("draft_n")]})
        if not x.get("draft_n"):
            why.append(f"{name}: the spec run reported no drafts")
        if y.get("draft_n"):
            why.append(f"{name}: the plain run reported drafts")
    ident = sum(r["identical"] for r in rows)
    return {"identical": ident, "of": len(a), "verified": not why, "why": why, "per_prompt": rows,
            "label": f"{ident}/{len(a)}" if not why else f"unverified ({ident}/{len(a)})"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--base", required=True, help="server root (http://host:port; a trailing /v1 is accepted)")
    c.add_argument("--model", default=None)
    c.add_argument("--out", required=True)
    c.add_argument("--tokens", type=int, default=TOKENS)
    c.add_argument("--long-tokens", type=int, default=6000, help="size of the long prompt (keep it under the served context)")
    k = sub.add_parser("compare")
    k.add_argument("spec")
    k.add_argument("plain")
    k.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        r = collect(a.base, a.model, a.tokens, a.long_tokens)
        json.dump(r, open(a.out, "w"), indent=1)
        print(f"{len(r['replies'])} replies -> {a.out} (drafts: {[x['draft_n'] for x in r['replies']]})")
        return 0
    r = compare(json.load(open(a.spec)), json.load(open(a.plain)))
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        print(f"spec vs plain, greedy: {r['label']} identical")
        for p in r["per_prompt"]:
            print(f"  {p['prompt']:6s} {'same' if p['identical'] else 'DIFF at char ' + str(p['common_prefix_chars'])}  tokens {p['tokens']}  drafts {p['draft_n']}")
        for w in r["why"]:
            print("  !", w)
    return 0 if r["verified"] and r["identical"] == r["of"] else 1


if __name__ == "__main__":
    sys.exit(main())
