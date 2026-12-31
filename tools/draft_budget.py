"""The budget of a drafted round of ONE user, by the number of drafts: the server's own engine and lone path (torch and MLX), one pack load, the same prompts.
Every round of an arm drafts exactly K tokens from the pack's head (no copies, no trees, no gate), so the arms differ by K alone; `plain` = one-row rounds.

  python tools/draft_budget.py PACK --device cuda|mlx --out DIR [--drafts 1,2,3,5,7] [--ctx 2048] [--new 128] [--sampled --seed 0,1] [--arms "name:ENV=V+..;.."]

Per arm and text: drafter ms, verify ms (pass + rewind), the rest of the round (host, taps, emit), tokens a round, accepted / reached by draft position, tok/s of
the whole reply, and the first token that leaves the plain text of this run. `policy` (run last) = the server's own choice, nothing forced.
Texts: the one-user cells of matrix_bench.py curves, or --prompt FILE (one text). The ids of every reply are kept in DIR/draft_budget.json.
"""
import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))


def args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drafts", default="1,2,3,5,7")
    ap.add_argument("--ctx", type=int, default=2048, help="prompt tokens, about")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--texts", default="code,prose")
    ap.add_argument("--prompt", help="a file: its text is the one user message")
    ap.add_argument("--sampled", action="store_true", help="the pack's sampling, --seed; default greedy")
    ap.add_argument("--seed", default="0", help="one or more, 0,1,2: a reply each")
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--arms", default="", help="environments compared in the same load, by turns: 'old:K=V;new:K=W'")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--no-policy", action="store_true")
    ap.add_argument("--no-plain", action="store_true", help="skip the plain arm (no reference text then)")
    return ap.parse_args()


def engine(a, cap: int):
    """(the server's engine, started and warm; its tokenizer; its chat family; the pack's sampling)"""
    from types import SimpleNamespace
    from kyojin_core.backends import registry as backends
    mlx = backends.has(a.device, "native_engine")
    if mlx:
        from kyojin_core.backends import mlx_buffers
        mlx_buffers.apply()
        from kyojin_core.server.mlx_engine import MlxEngine as Engine
        from kyojin_core.server.mlx_meta import load_meta
        pk, kw = load_meta(a.pack, None), dict(reserve=256)
    else:
        from kyojin_core.server import alloc
        from kyojin_core.server.batch_engine import BatchGraphEngine as Engine
        from kyojin_core.server.graph_engine import load_pack
        alloc.apply_default(model=a.pack)
        pk, kw = load_pack(a.pack, a.device, None), {}
        alloc.apply_default(model=a.pack, loaded=True)
    from kyojin_core.chat import registry
    from kyojin_core.server import sampling_defaults
    fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=pk.tok_dir or a.pack)
    warm = pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": "Say hello."}]}).prompt)
    eng = Engine.from_pack(pk, cap, slots=a.slots, warm_ids=warm, **kw)
    eng.start()
    eng.ready.wait()
    if getattr(eng, "load_error", None):
        sys.exit(f"engine: {eng.load_error}")
    none = SimpleNamespace(**{f"default_{k}": None for k, _ in sampling_defaults.FLAGS}, default_max_tokens=None)
    return eng, pk.tokenizer, fam, sampling_defaults.for_pack(none, a.pack, pk.tok_dir)[0]


class Forced:
    """every round of the lone path drafts `k` tokens (None: the server's policy, untouched) and is written down"""

    def __init__(self):
        from kyojin_core.spec import policy as P
        self.k, self.rows = None, []
        round_, observe, plain_run = P.DraftPolicy.round, P.DraftPolicy.observe, P.DraftPolicy.plain_run
        me = self

        def fixed(dp, dr, left, hold=False, catch_up=None):
            if me.k is None:
                return round_(dp, dr, left, hold=hold, catch_up=catch_up)
            dp.be_plain, dp.plain = True, me.k == 0                 # be_plain: the controller neither decides nor learns
            if me.k == 0:
                return []
            if catch_up is not None:
                catch_up()
            n = min(me.k, int(left))
            if n <= 0:
                return []
            return list(dr.propose_conf(n)[0]) if hasattr(dr, "propose_conf") else list(dr.propose(n))

        def seen(dp, drafted, emitted, accepted, ms, ctl_ms=None, captured=False, rows=None, **note):
            me.rows.append(dict(d=drafted, e=emitted, a=accepted, ms=ms, draft=note.get("draft_ms"), verify=note.get("verify_ms"), cap=bool(captured), rows=rows))
            if me.k is None:
                return observe(dp, drafted, emitted, accepted, ms, ctl_ms, captured=captured, rows=rows, **note)

        P.DraftPolicy.round, P.DraftPolicy.observe = fixed, seen
        P.DraftPolicy.plain_run = lambda dp: plain_run(dp) if me.k is None else 0


def read(eng, ids, new, sampling):
    from kyojin_core.server.api import Sampling
    h = eng.submit(list(ids), max_new=new, sampling=Sampling(**sampling), stop_ids=())
    toks, at = [], []
    while True:
        ev = h.events.get(timeout=600)
        if ev[0] != "tok":
            if ev[0] == "error":
                raise RuntimeError(ev)
            return toks, at
        got = ev[1] if isinstance(ev[1], (list, tuple)) else [ev[1]]
        toks += [int(t) for t in got]
        at += [time.perf_counter()] * len(got)


def cell(rows, toks, at, skip=3) -> dict:
    """one reply: the rounds after the first `skip`, captures left out of the times"""
    med = lambda xs: round(statistics.median(xs), 2) if xs else None                         # noqa: E731
    use = [r for r in rows[skip:] if not r["cap"]]
    by_d = {}
    for r in use:
        by_d.setdefault(r["d"], []).append(r)
    top = max((r["d"] for r in rows), default=0)
    reach = [sum(1 for r in rows if r["d"] > j and r["a"] >= j) for j in range(top)]
    hit = [sum(1 for r in rows if r["a"] > j) for j in range(top)]
    out = {"tokens": len(toks), "tok_s": round((len(toks) - 1) / (at[-1] - at[0]), 1) if len(at) > 1 and at[-1] > at[0] else None,
           "rounds": len(rows), "drafted_rounds": sum(1 for r in rows if r["d"]), "tokens_a_round": round(sum(r["e"] for r in rows) / max(1, len(rows)), 2),
           "accepted": round(sum(r["a"] for r in rows) / max(1, sum(r["d"] for r in rows)), 3), "reached": reach, "hit": hit,
           "by_position": [round(x / n, 3) if n else None for x, n in zip(hit, reach)]}
    out["ms"] = {d: {"n": len(rs), "round": med([r["ms"] for r in rs]), "draft": med([r["draft"] for r in rs if r["draft"] is not None]),
                     "verify": med([r["verify"] for r in rs if r["verify"] is not None]),
                     "rest": med([r["ms"] - (r["draft"] or 0.0) - (r["verify"] or 0.0) for r in rs])} for d, rs in sorted(by_d.items())}
    return out


def main():
    a = args()
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("KYOJIN_SPEC_LOOKUP", "0")                  # the head alone: a copied span is another drafter
    from matrix_bench import ASK, Haystack
    force = Forced()
    t0 = time.time()
    eng, tok, fam, samp = engine(a, a.ctx + a.new + 2048)
    samp = {k: v for k, v in samp.items() if k in ("temperature", "top_p", "top_k", "min_p")} if a.sampled else {"temperature": 0.0}
    seeds = [int(x) for x in a.seed.split(",")] if a.sampled else [None]
    chat = lambda s: tok.encode(fam.render({"messages": [{"role": "user", "content": s}]}).prompt)                                    # noqa: E731
    texts = {}
    if a.prompt:
        texts["file"] = chat(open(a.prompt).read())
    else:
        for kind in a.texts.split(","):
            hay = Haystack(seed=0, kind=kind, include_passkey=False)
            doc = hay.take(a.ctx * 4)
            doc = doc[:int(len(doc) * a.ctx / max(1, len(tok.encode(doc))))]
            texts[kind] = chat(f"Document budget-{kind}.\n\n" + ("```python\n" if kind == "code" else "") + doc.rstrip() + ASK[kind])
    print(f"loaded and warm in {time.time() - t0:.0f} s; sampling {samp}; prompts { {k: len(v) for k, v in texts.items()} }", flush=True)
    envs = [(s.partition(":")[0], dict(kv.split("=", 1) for kv in s.partition(":")[2].split("+") if kv)) for s in a.arms.split(";") if s] or [("", {})]
    keys = sorted({k for _, e in envs for k in e})
    ks = ([] if a.no_plain else [0]) + [int(x) for x in a.drafts.split(",") if x] + ([] if a.no_policy else [None])
    res = {"pack": a.pack, "device": a.device, "sampling": samp, "cells": []}
    plain = {}
    for rep in range(a.reps):
        for (kind, ids), seed, k in ((t, s, k) for t in texts.items() for s in seeds for k in ks):
            for name, env in (envs if rep % 2 == 0 else envs[::-1]):
                for key in keys:
                    os.environ.pop(key, None)
                os.environ.update(env)
                force.k, force.rows = k, []
                toks, at = read(eng, ids, a.new, samp if seed is None else {**samp, "seed": seed})
                c = cell(force.rows, toks, at)
                ref = toks if a.no_plain else plain.setdefault((kind, seed), toks)
                c.update(text=kind, seed=seed, drafts="policy" if k is None else k, arm=name, rep=rep, ids=toks,
                         by_round=[[r["d"], r["rows"], r["a"], round(r["ms"], 2), r["draft"] and round(r["draft"], 2)] for r in force.rows],      # drafts, tree rows, accepted, ms, draft ms
                         leaves_plain_at=next((i for i, (x, y) in enumerate(zip(toks, ref)) if x != y), None))
                res["cells"].append(c)
                ms = "  ".join(f"[{d}: {m['n']}x {m['round']} = draft {m['draft']} + verify {m['verify']} + rest {m['rest']}]" for d, m in c["ms"].items())
                print(f"{kind:5s} {name:6s} {'' if seed is None else f'seed {seed} '}drafts={c['drafts']!s:6s} {c['tok_s']} tok/s  {c['tokens_a_round']} tok/round  acc {c['accepted']}  by pos {c['by_position']}"
                      f"  leaves plain at {c['leaves_plain_at']}\n      {ms}", flush=True)
                json.dump(res, open(os.path.join(a.out, "draft_budget.json"), "w"))
    eng.stop()


if __name__ == "__main__":
    main()
