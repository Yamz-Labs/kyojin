#!/usr/bin/env python3
"""Synthetic op bench of the EXL3 prefill routed experts on MLX (ext/mlx/moe_prefill.MoePrefill, fused trellis decode + NAX matmul2d): random trellis
stacks at the real shapes and bitrate mix, random top-k routing (optionally skewed), no model load. Each arm sets ext.mlx flags or module attributes,
replays the same inputs and reports ms, useful TFLOP/s = 2 * T * k * 3 * H * F / t, % of --peak, max |diff| vs the first arm.

Real shapes (pack headers, cb mul1):
  ernie  --E 512 --k 10 --H 2048 --F 2048 --K 2:506,3:6          (latent experts)
  ds41   --E 384 --k 6  --H 5120 --F 2304 --K 2:243,3:141
  PYTHONPATH=. python tools/bench_moe_pf_exl3.py --E 512 --k 10 --H 2048 --F 2048 --K 2:506,3:6 --T 8192 --arms "base"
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


def k_list(spec: str, E: int) -> list[int]:
    """'2:506,3:6' -> per-expert bitrates (classes interleaved deterministically so ids do not sort by class)"""
    ks = []
    for part in spec.split(","):
        k, n = (part.split(":") + ["0"])[:2]
        ks += [int(k)] * (int(n) or E)
    ks = (ks + [ks[-1]] * E)[:E]
    import random
    random.Random(0).shuffle(ks)
    return ks


def make_stack(mx, E, kin, nout, ks, cb="mul1", seed=0):
    from kyojin_core.ext.mlx.moe import Stack
    kt, nt = kin // 16, nout // 16
    per = [kt * nt * 8 * k for k in ks]
    off = [0]
    for p in per:
        off.append(off[-1] + p)
    mx.random.seed(seed)
    words = mx.random.randint(0, 2 ** 31 - 1, (off[-1],), dtype=mx.int32).view(mx.uint32)
    sgn = lambda n: (mx.random.bernoulli(0.5, (E, n)).astype(mx.float16) * 2 - 1)  # noqa: E731
    st = Stack(words, mx.array(off, dtype=mx.uint32), mx.array(ks, dtype=mx.uint8), sgn(kin), sgn(nout), kt, nt, cb)
    mx.eval(st.words, st.offset, st.k, st.suh, st.svh)
    return st


def routing(mx, T, E, k, skew, seed=1):
    """top-k of random logits + skew * log-popularity (Zipf-like expert popularity when skew > 0); softmax weights over the k"""
    mx.random.seed(seed)
    lg = mx.random.normal((T, E))
    if skew:
        pop = -skew * mx.log(mx.arange(1, E + 1, dtype=mx.float32))
        lg = lg + pop[mx.random.permutation(E)]
    ids = mx.argsort(-lg, axis=-1)[:, :k].astype(mx.int32)
    w = mx.softmax(mx.take_along_axis(lg, ids, axis=-1), axis=-1).astype(mx.float32)
    mx.eval(ids, w)
    return ids, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--H", type=int, default=2048)
    ap.add_argument("--F", type=int, default=2048)
    ap.add_argument("--K", default="2")
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--skew", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--peak", type=float, default=97.2)
    ap.add_argument("--arms", default="base")
    ap.add_argument("--json", default="")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    import mlx.core as mx
    from kyojin_core.ext.mlx.moe import MoeGather
    from kyojin_core.ext.mlx.moe_prefill import MoePrefill
    from kyojin_core.ext.mlx import flags as FL

    ks = k_list(a.K, a.E)
    t0 = time.perf_counter()
    g = make_stack(mx, a.E, a.H, a.F, ks, seed=1)
    u = make_stack(mx, a.E, a.H, a.F, ks, seed=2)
    d = make_stack(mx, a.E, a.F, a.H, ks, seed=3)
    moe = MoeGather(g, u, d, a.k)
    mx.random.seed(4)
    x = (mx.random.normal((a.T, a.H)) * 0.5).astype(mx.float16)
    ids, w = routing(mx, a.T, a.E, a.k, a.skew)
    import numpy as np
    c = np.bincount(np.array(ids).reshape(-1), minlength=a.E)
    print(f"# setup {time.perf_counter() - t0:.1f}s; rows/expert mean {c.mean():.0f} max {c.max()} min {c.min()} active {(c > 0).sum()}", flush=True)
    fl = 2.0 * a.T * a.k * 3 * a.H * a.F

    def arm_apply(spec):
        undo = []
        for item in [t for t in spec.split(",") if t and t != "base"]:
            key, v = item.split("=", 1)
            if "." in key:
                mod, attr = key.rsplit(".", 1)
                m = importlib.import_module("kyojin_core.ext.mlx." + mod)
                old = getattr(m, attr)
                setattr(m, attr, type(old)(int(v)) if isinstance(old, (bool, int)) else type(old)(v))
                undo.append(lambda m=m, attr=attr, old=old: setattr(m, attr, old))
            else:
                old = FL.value(key)
                os.environ[FL.FLAGS[key].env] = v
                undo.append(lambda key=key, old=old: os.environ.__setitem__(FL.FLAGS[key].env, old))
        return undo

    ref, res = None, {}
    for n_arm, spec in enumerate(a.arms.split(";")):
        undo = arm_apply(spec)
        try:
            pf = MoePrefill(moe)
            ts = []
            for it in range(a.iters + 1):
                mx.synchronize(); t = time.perf_counter()
                y = pf(x, ids, w); mx.eval(y)
                mx.synchronize()
                if it:
                    ts.append((time.perf_counter() - t) * 1e3)
            diff = None
            if ref is None:
                ref = y.astype(mx.float32)
            else:
                diff = float(mx.max(mx.abs(y.astype(mx.float32) - ref)).item())
            ms = statistics.median(ts)
            tf = fl / ms / 1e9
            row = {"tag": a.tag, "arm": spec, "E": a.E, "k": a.k, "H": a.H, "F": a.F, "T": a.T, "K": a.K, "skew": a.skew, "ms": round(ms, 2),
                   "min_ms": round(min(ts), 2), "tflops": round(tf, 1), "pct_peak": round(100 * tf / a.peak, 1), "floor_ms": round(fl / a.peak / 1e9, 2),
                   "maxdiff": diff}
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
