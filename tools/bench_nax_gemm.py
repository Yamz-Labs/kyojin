#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Microbench of the routed EXL3 x NAX expert GEMM alone (metal_nax.expert_gemm), synthetic stacks at real shapes, no routing / rot / combine.

Arms (';'-separated): full[+bt][:bmu,nmb,bns,bks] ('+bt': the pf_moe_btab block-table grid).

  PYTHONPATH=. python tools/bench_nax_gemm.py --E 512 --rows 160 --kin 2048 --nout 2048 --nproj 2 --arms "full;full:32,2,32,64"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=512, help="experts in the launch")
    ap.add_argument("--rows", type=int, default=160, help="rows per expert (balanced)")
    ap.add_argument("--kin", type=int, default=2048)
    ap.add_argument("--nout", type=int, default=2048)
    ap.add_argument("--nproj", type=int, default=2, help="2 = gate + up in one launch")
    ap.add_argument("--K", type=int, default=2, help="bitrate of every expert")
    ap.add_argument("--spread", default="", help="'poisson': rows per expert ~ Poisson(--rows) (seeded) instead of all equal")
    ap.add_argument("--maxrows", type=int, default=0, help="launch grid sized for this many rows per expert (empty threadgroups above the real rows)")
    ap.add_argument("--arms", default="full")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--tag", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import mlx.core as mx
    from kyojin_core.ext.mlx import metal_nax as NX
    from tools.bench_moe_pf_exl3 import make_stack

    E, R = a.E, a.rows
    stacks = tuple(make_stack(mx, E, a.kin, a.nout, [a.K] * E, seed=s) for s in range(a.nproj))
    import numpy as np
    if a.spread.startswith("zipf"):         # 'zipf0.7': top-k counts of random logits + skew * log-popularity (bench_moe_pf_exl3 --skew), k = R * E / 8192
        rng = np.random.default_rng(1)
        k = max(1, round(R * E / 8192))
        lg = rng.standard_normal((8192, E)) + (-float(a.spread[4:]) * np.log(np.arange(1, E + 1)))[rng.permutation(E)]
        counts = np.bincount(np.argpartition(-lg, k, axis=1)[:, :k].ravel(), minlength=E)
    else:
        counts = np.random.default_rng(5).poisson(R, E) if a.spread == "poisson" else np.full(E, R)
    n = int(counts.sum())
    mx.random.seed(3)
    A = (mx.random.normal((a.nproj * n, a.kin)) * 0.5).astype(mx.float16)
    eids = mx.arange(E, dtype=mx.int32)
    cl = mx.array(np.r_[0, np.cumsum(counts)].astype(np.uint32))
    R = max(int(counts.max()), a.maxrows)                   # maxrows of the launch
    rowoff = cl if a.nproj == 1 else mx.concatenate([cl[:-1], cl + n])
    mx.eval(A, eids, rowoff)
    flops = 2.0 * a.nproj * n * a.kin * a.nout
    ref = None
    for spec in a.arms.split(";"):
        mode, _, cs = spec.partition(":")
        mode, bt = (mode[:-3], True) if mode.endswith("+bt") else (mode, False)      # '+bt': pf_moe_btab block-table grid
        assert mode == "full", mode
        cfg = tuple(int(v) for v in cs.split(",")) if cs else NX.pick_cfg(counts)
        btab = NX.block_table(counts, cfg[0] * cfg[1]) if bt else None
        def run():
            return NX.expert_gemm(stacks, eids, rowoff, A, a.nproj * n, R, cfg, ks=(a.K,), btab=btab)
        y = run()
        mx.eval(y)
        for _ in range(3):
            mx.eval(run())
        ts = []
        for _ in range(a.iters):
            t0 = time.perf_counter()
            mx.eval(run())
            ts.append(time.perf_counter() - t0)
        ts.sort()
        ms = 1e3 * ts[len(ts) // 2]
        diff = None
        if ref is None:
            ref = y
        else:
            diff = float(mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32))))
        rec = {"tag": a.tag, "arm": spec, "cfg": cfg, "E": E, "rows": a.rows, "spread": a.spread, "maxrows": R, "kin": a.kin, "nout": a.nout, "nproj": a.nproj,
               "K": a.K, "ms": round(ms, 3), "min_ms": round(1e3 * ts[0], 3), "tflops": round(flops / ms / 1e9, 1), "maxdiff": diff}
        print(json.dumps(rec), flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
