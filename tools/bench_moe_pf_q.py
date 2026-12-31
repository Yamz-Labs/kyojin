#!/usr/bin/env python3
"""Synthetic op bench of the prefill routed experts on PackedExperts stacks (backends/mlx_moe_experts: nvfp4 / mxfp8 / affine, mx.gather_qmm on
sorted slots + GLU + combine), random stacks at the real shapes, random top-k routing (optionally skewed), no model load. Each arm sets module
attributes ('mod.attr=v', mod under kyojin_core) or env vars ('ENV=v'), replays the same inputs and reports ms, useful TFLOP/s = 2 * T * k * 3 * H * F / t,
% of --peak, max |diff| vs the first arm, and (--prof) the per-stage split of the pass (sync per stage).

Real shapes:
  inkling2  --E 128 --k 8 --H 2304 --F 1152 --mode nvfp4 --rows interleaved --act situ   (48 layer passes per token)
  latent    --E 512 --k 10 --H 768 --F 4096 --mode mxfp4 --act relu2_clamp@16
  PYTHONPATH=. python tools/bench_moe_pf_q.py --E 128 --k 8 --H 2304 --F 1152 --T 8192 --arms "base"
Run under ~/work/locks/gpulock mac (hold < 2 min)."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_q(mx, E, N, K, mode, rows, seed, sdt=None):
    from kyojin_core.graph.packed_experts import PackedExperts
    w = mx.random.normal((E, N, K), key=mx.random.key(seed)).astype(mx.float16) * (K ** -0.5)
    if mode == "affine":
        q, s, b = mx.quantize(w.astype(sdt or w.dtype), group_size=64, bits=4)      # sdt = type of the scales: not that of the rows = fp32 products in MLX
        qe = PackedExperts(q, s, "affine", None, rows, biases=b, group_size=64, bits=4)
    else:
        q, s = mx.quantize(w, mode=mode)
        fac = mx.random.uniform(0.5, 1.5, (E,), key=mx.random.key(seed + 100)).astype(mx.float32) if mode == "nvfp4" else None
        qe = PackedExperts(q, s, mode, fac, rows)
    mx.eval(*qe.arrays())
    return qe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=128)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--H", type=int, default=2304)
    ap.add_argument("--F", type=int, default=1152)
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--mode", default="nvfp4")
    ap.add_argument("--rows", default="interleaved")
    ap.add_argument("--act", default="situ")
    ap.add_argument("--beta", type=float, default=8.0)
    ap.add_argument("--linear_beta", type=float, default=8.0)
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--xdt", default="bfloat16", help="dtype of x (the served stream: float32 | bfloat16 | float16)")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--peak", type=float, default=100.0)
    ap.add_argument("--arms", default="base")
    ap.add_argument("--tiles", default="none", help="none | keep | drop: prepare_tiles first (the served decode layout; drop = prefill rebuilds the stored bytes per call)")
    ap.add_argument("--prof", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import mlx.core as mx
    import numpy as np
    from kyojin_core.backends import mlx_moe_experts as ME
    from kyojin_core.graph import packed_experts as PX
    from bench_moe_pf_exl3 import routing
    t0 = time.perf_counter()
    gated = not a.act.startswith("relu2")
    gu = make_q(mx, a.E, (1 + gated) * a.F, a.H, a.mode, a.rows, 1, getattr(mx, a.xdt))
    dn = make_q(mx, a.E, a.H, a.F, a.mode, "concat", 2, getattr(mx, a.xdt))
    if a.tiles != "none":
        print("# prepare_tiles", ME.prepare_tiles(gu, dn, drop_stored=(a.tiles == "drop")), flush=True)
    x = (mx.random.normal((a.T, a.H), key=mx.random.key(4)) * 0.5).astype(getattr(mx, a.xdt))
    ids, w = routing(mx, a.T, a.E, a.k, a.skew)
    mx.eval(x, ids, w)
    c = np.bincount(np.array(ids).reshape(-1), minlength=a.E)
    print(f"# setup {time.perf_counter() - t0:.1f}s; rows/expert mean {c.mean():.0f} max {c.max()} min {c.min()} active {(c > 0).sum()}", flush=True)
    fl = 2.0 * a.T * a.k * (2 + gated) * a.H * a.F
    kw = dict(act=a.act, gate_up=gu, down=dn, beta=a.beta, linear_beta=a.linear_beta)

    def arm_apply(spec):
        undo = []
        for item in [t for t in spec.split(",") if t and t != "base"]:
            key, v = item.split("=", 1)
            if "." in key:
                mod, attr = key.rsplit(".", 1)
                m = importlib.import_module("kyojin_core." + mod)
                old = getattr(m, attr)
                setattr(m, attr, type(old)(int(v)) if isinstance(old, (bool, int)) else type(old)(v))
                undo.append(lambda m=m, attr=attr, old=old: setattr(m, attr, old))
            else:
                old = os.environ.get(key)
                os.environ[key] = v
                undo.append(lambda key=key, old=old: os.environ.pop(key, None) if old is None else os.environ.__setitem__(key, old))
        return undo

    def prof_run():
        """Stage split of the sorted path (the port's own calls, sync per stage)."""
        st = {}
        c = PX.check(x, ids, w, **kw)
        p = ME._QPass(c, *ME._stored(gu, dn), True)
        t = time.perf_counter()
        q = p.sort(x, ids, w); mx.eval(q.xs, q.ids, q.inv)
        st["sort_gather"] = time.perf_counter() - t; t = time.perf_counter()
        g = p.mm("gate_up", p.decode("gate_up", q, None), q, None, q.xs); mx.eval(g)
        st["gate_up"] = time.perf_counter() - t; t = time.perf_counter()
        h = p.act(q, None, g); mx.eval(h)
        st["glu"] = time.perf_counter() - t; t = time.perf_counter()
        y = p.mm("down", p.decode("down", q, None), q, None, h); mx.eval(y)
        st["down"] = time.perf_counter() - t; t = time.perf_counter()
        mx.eval(p.combine(q, [y]))
        st["combine"] = time.perf_counter() - t
        return {kk: round(vv * 1e3, 2) for kk, vv in st.items()}

    ref, res = None, {}
    for n_arm, spec in enumerate(a.arms.split(";")):
        undo = arm_apply(spec)
        try:
            ts = []
            for it in range(a.iters + 1):
                mx.synchronize(); t = time.perf_counter()
                y = PX.run(ME.MlxPacked(), x, ids, w, **kw); mx.eval(y)
                mx.synchronize()
                if it:
                    ts.append((time.perf_counter() - t) * 1e3)
            prof = prof_run() if (a.prof and n_arm == 0) else None
            diff = None
            if ref is None:
                ref = y.astype(mx.float32)
            else:
                diff = float(mx.max(mx.abs(y.astype(mx.float32) - ref)).item())
            ms = statistics.median(ts)
            tf = fl / ms / 1e9
            row = {"tag": a.tag, "arm": spec, "E": a.E, "k": a.k, "H": a.H, "F": a.F, "T": a.T, "mode": a.mode, "skew": a.skew, "ms": round(ms, 2),
                   "min_ms": round(min(ts), 2), "tflops": round(tf, 1), "pct_peak": round(100 * tf / a.peak, 1), "floor_ms": round(fl / a.peak / 1e9, 2),
                   "maxdiff": diff, "prof": prof}
            res[spec] = row
            print(json.dumps(row), flush=True)
        finally:
            for fn in reversed(undo):
                fn()
    if a.json:
        with open(a.json, "a") as f:
            for r in res.values():
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
