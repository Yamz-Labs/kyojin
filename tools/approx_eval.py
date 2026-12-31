#!/usr/bin/env python3
"""Served quality eval for approximations: option ON vs OFF on the same server, graded exact-answer prompts.

An approximation (lossy kernel, screen, quantized path...) is acceptable only if a real eval shows no quality loss. This
tool gives that eval with no server-side change: it needs only /v1/chat/completions.

  run      N graded prompts (deterministic from --seed, 5 families, all with one exact integer answer, graded by
           agent_bench.verify_answer) sent to one server at temperature 0 -> one JSON (answers, texts, correct flags).
           Run it once per arm (server restarted with the option OFF, then ON; same --seed/--n/--max-tokens).
  compare  OFF.json ON.json -> paired report and verdict.

Families: ledger (key lookup + arithmetic), count (items of one kind in a list), sort (k-th element of a sorted list),
expr (evaluate a nested integer expression), needle (passkey in filler, --needle-tokens long).

Verdict (exit 2 = FAIL):
  accuracy   ON may lose at most --max-drop (absolute, default 0.02) AND the one-sided exact sign test on the discordant
             pairs (OFF right / ON wrong vs the reverse) must not reject "no loss" at --alpha (default 0.05).
  agreement  fraction of prompts whose ON text equals OFF text, and mean common-prefix chars / length, are reported
             (informational: a bit-exact option scores 1.0; an approximation that flips answers shows up in accuracy).
  noise      if two OFF runs are given (compare OFF.json ON.json --off2 OFF2.json) their answer disagreement is the
             nondeterminism floor, reported next to the ON/OFF disagreement.
Perplexity / KL slices are in-process: use tools/quality_gate.py (teacher-forced KL against a reference).

Usage:
  python tools/approx_eval.py run --base-url http://127.0.0.1:8080 --n 200 --out off.json
  python tools/approx_eval.py run --base-url http://127.0.0.1:8080 --n 200 --out on.json
  python tools/approx_eval.py compare off.json on.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import importlib.util
import json
import math
import pathlib
import random
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("agent_bench", _HERE / "agent_bench.py")
ab = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("agent_bench", ab)
_spec.loader.exec_module(ab)

FAMILIES = ("ledger", "count", "sort", "expr", "needle")
_FRUITS = ("apple", "pear", "plum", "fig", "lime", "kiwi", "date", "peach", "mango", "grape")
_TAIL = "Reply concisely and finish with `ANSWER: <integer>`."


def _ledger(rng, i):
    n = 8
    keys = [f"{ab._NODE_PREFIXES[j % 10]}_{i:03d}_{j}" for j in range(n)]
    vals = {k: rng.randint(12, 489) for k in keys}
    a, b = rng.sample(keys, 2)
    op = rng.choice("+-")
    body = "\n".join(f"  {k} = {vals[k]}" for k in keys)
    ans = vals[a] + vals[b] if op == "+" else vals[a] - vals[b]
    return f"Ledger:\n{body}\n\nCompute {a} {op} {b}. {_TAIL}", ans


def _count(rng, i):
    items = [rng.choice(_FRUITS) for _ in range(rng.randint(25, 45))]
    target = rng.choice(_FRUITS[:5])
    return f"List: {', '.join(items)}.\n\nHow many times does '{target}' appear? {_TAIL}", items.count(target)


def _sort(rng, i):
    xs = rng.sample(range(10, 999), rng.randint(9, 15))
    k = rng.randint(2, len(xs) - 1)
    return f"Numbers: {', '.join(map(str, xs))}.\n\nSort ascending and give the number at position {k} (1-based). {_TAIL}", sorted(xs)[k - 1]


def _expr(rng, i):
    def term(d):
        if d == 0:
            return str(rng.randint(2, 19))
        return f"({term(d - 1)} {rng.choice('+-*')} {term(d - 1)})"
    e = term(2)
    return f"Evaluate exactly: {e}\n{_TAIL}", eval(e)  # nosec: expression built from digits and + - * only


def _needle_factory(tokens):
    def needle(rng, i):
        code = rng.randint(10000, 99999)
        filler = [f"The {rng.choice(ab._PREFIX_WORDS)} {rng.choice(ab._PREFIX_WORDS)} stays {rng.choice(ab._PREFIX_WORDS)}."
                  for _ in range(max(8, tokens // 8))]
        filler.insert(rng.randrange(len(filler)), f"The secret passkey is {code}.")
        return f"{' '.join(filler)}\n\nWhat is the secret passkey? {_TAIL}", code
    return needle


def build_set(n, seed, needle_tokens=1500):
    gens = {"ledger": _ledger, "count": _count, "sort": _sort, "expr": _expr, "needle": _needle_factory(needle_tokens)}
    out = []
    for i in range(n):
        fam = FAMILIES[i % len(FAMILIES)]
        rng = random.Random(f"{seed}/{fam}/{i}")
        prompt, ans = gens[fam](rng, i)
        out.append({"id": i, "family": fam, "prompt": prompt, "answer": int(ans)})
    return out


def _one(item, base_url, model, max_tokens, timeout, api_key):
    r = ab.stream_chat_completion(
        base_url, model,
        [{"role": "system", "content": "You are a precise assistant. End with the exact line `ANSWER: <integer>`."},
         {"role": "user", "content": item["prompt"]}],
        max_tokens=max_tokens, temperature=0.0, timeout=timeout, api_key=api_key)
    ok, got = (False, None) if r["error"] else ab.verify_answer(r["content"], item["answer"])
    return {"id": item["id"], "family": item["family"], "expected": item["answer"], "got": got, "correct": bool(ok),
            "text": r["content"], "error": r["error"], "completion_tokens": r["completion_tokens"]}


def cmd_run(a):
    base = a.base_url.rstrip("/")
    model = a.model or ab.discover_model(base, api_key=a.api_key)
    items = build_set(a.n, a.seed, a.needle_tokens)
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(lambda it: _one(it, base, model, a.max_tokens, a.timeout, a.api_key), items))
    errs = sum(1 for r in rows if r["error"])
    acc = sum(r["correct"] for r in rows) / len(rows)
    payload = {"config": {"base_url": base, "model": model, "n": a.n, "seed": a.seed, "max_tokens": a.max_tokens,
                          "needle_tokens": a.needle_tokens, "label": a.label}, "rows": rows}
    pathlib.Path(a.out).write_text(json.dumps(payload, indent=1))
    print(f"approx_eval run: n={len(rows)} acc={acc:.4f} errors={errs} -> {a.out}")
    return 1 if errs else 0


def sign_test_p(worse, better):
    """One-sided exact binomial P(X >= worse | n=worse+better, p=.5): small p = ON is significantly worse."""
    n = worse + better
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(worse, n + 1)) / 2 ** n


def _prefix(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


def compare(off, on, max_drop=0.02, alpha=0.05, off2=None):
    ro, rn = off["rows"], on["rows"]
    if [r["id"] for r in ro] != [r["id"] for r in rn] or off["config"]["seed"] != on["config"]["seed"] \
            or off["config"]["n"] != on["config"]["n"]:
        raise ValueError("OFF and ON were not run on the same set (n/seed/ids differ)")
    n = len(ro)
    rep = {"n": n, "families": {}}
    worse = sum(1 for a, b in zip(ro, rn) if a["correct"] and not b["correct"])
    better = sum(1 for a, b in zip(ro, rn) if b["correct"] and not a["correct"])
    acc_off = sum(r["correct"] for r in ro) / n
    acc_on = sum(r["correct"] for r in rn) / n
    for fam in FAMILIES:
        idx = [i for i, r in enumerate(ro) if r["family"] == fam]
        if idx:
            rep["families"][fam] = {"n": len(idx), "off": sum(ro[i]["correct"] for i in idx) / len(idx),
                                    "on": sum(rn[i]["correct"] for i in idx) / len(idx)}
    same = sum(1 for a, b in zip(ro, rn) if a["text"] == b["text"])
    pre = sum(_prefix(a["text"], b["text"]) / max(1, len(a["text"]), len(b["text"])) for a, b in zip(ro, rn)) / n
    errs = sum(1 for r in ro + rn if r["error"])
    p = sign_test_p(worse, better)
    drop = acc_off - acc_on
    rep.update(acc_off=acc_off, acc_on=acc_on, drop=drop, off_right_on_wrong=worse, on_right_off_wrong=better,
               sign_test_p=p, text_identical=same / n, prefix_frac=pre, errors=errs)
    if off2:
        rep["noise_text_identical"] = sum(1 for a, b in zip(ro, off2["rows"]) if a["text"] == b["text"]) / n
        rep["noise_acc_off2"] = sum(r["correct"] for r in off2["rows"]) / n
    why = []
    if errs:
        why.append(f"{errs} request errors")
    if drop > max_drop:
        why.append(f"accuracy drop {drop:.4f} > {max_drop}")
    if p < alpha:
        why.append(f"sign test p={p:.4f} < {alpha} ({worse} lost vs {better} gained)")
    rep["verdict"] = "FAIL" if why else "PASS"
    rep["reasons"] = why
    return rep


def cmd_compare(a):
    load = lambda p: json.loads(pathlib.Path(p).read_text())
    rep = compare(load(a.off), load(a.on), a.max_drop, a.alpha, load(a.off2) if a.off2 else None)
    print(f"n={rep['n']} acc OFF {rep['acc_off']:.4f} ON {rep['acc_on']:.4f} drop {rep['drop']:+.4f} | "
          f"lost {rep['off_right_on_wrong']} gained {rep['on_right_off_wrong']} sign p={rep['sign_test_p']:.4f}")
    for fam, d in rep["families"].items():
        print(f"  {fam:7s} n={d['n']:3d} OFF {d['off']:.3f} ON {d['on']:.3f}")
    print(f"text identical {rep['text_identical']:.3f}, mean common-prefix {rep['prefix_frac']:.3f}"
          + (f", OFF-vs-OFF2 identical {rep['noise_text_identical']:.3f}" if "noise_text_identical" in rep else ""))
    print(f"VERDICT {rep['verdict']}" + (": " + "; ".join(rep["reasons"]) if rep["reasons"] else ""))
    if a.json_out:
        pathlib.Path(a.json_out).write_text(json.dumps(rep, indent=1))
    return 2 if rep["verdict"] == "FAIL" else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--base-url", default="http://127.0.0.1:8080")
    r.add_argument("--model")
    r.add_argument("--api-key")
    r.add_argument("--n", type=int, default=200)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--max-tokens", type=int, default=256)
    r.add_argument("--needle-tokens", type=int, default=1500)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument("--label", default="")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_run)
    c = sp.add_parser("compare")
    c.add_argument("off")
    c.add_argument("on")
    c.add_argument("--off2")
    c.add_argument("--max-drop", type=float, default=0.02)
    c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument("--json-out")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
