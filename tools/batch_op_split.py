#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-block split of ONE eager batched decode step (MLX), N lanes vs 1 lane: synced ms and node count per block kind.
A block whose ms grows ~N x (and whose count is N x) between N=1 and N=B runs per session; the work list of batched multi-user decode.
usage: python tools/batch_op_split.py MODEL 1,8 [--steps 6] [--prompt 64]   (BD.ROUNDS.COMPILE forced off: the eager pass is what prof times)"""
import argparse, json, os, sys

import mlx.core as mx
from kyojin_core.engine import state_kinds  # noqa: F401
from kyojin_core import device

device.install("mlx")
from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.server.mlx_engine import stepper_builder
from kyojin_core.server.mlx_meta import load_meta

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("ns"); ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--prompt", type=int, default=64); ap.add_argument("--out", default=None)
a = ap.parse_args()
BD.ROUNDS.COMPILE = False
meta = load_meta(a.model)
fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
s0 = fac(meta.path, meta.cfg, cap=int(os.environ.get("CAP", "2048")), chunk=512)()
pool, res = [s0], {}
for N in [int(x) for x in a.ns.split(",")]:
    while len(pool) < N:
        pool.append(s0.rebuild())
    L = pool[:N]
    for i, ln in enumerate(L):
        ln.drafter, ln.spec_depth, ln.aux = None, 0, ()
        if ln.n == 0:
            ln.prefill([1000 + 7 * i + j for j in range(a.prompt)])
    mx.synchronize()
    toks = [1234 + i for i in range(N)]
    for _ in range(3):
        am, _ = BD.batch_step(L, toks); toks = [int(x) for x in am.tolist()]
    prof = {}
    for _ in range(a.steps):
        am, _ = BD.batch_step(L, toks, prof=prof); toks = [int(x) for x in am.tolist()]
    res[N] = {k: v / a.steps for k, v in prof.items()}
    print(f"N={N} total synced ms/step {sum(v for k, v in prof.items() if not k.startswith('#')) / a.steps * 1e3:.1f}", flush=True)
ns = sorted(res)
lo, hi = ns[0], ns[-1]
print(f"{'block':28s} {'ms@%d' % lo:>8s} {'ms@%d' % hi:>8s} {'ratio':>6s} {'n@%d' % lo:>6s} {'n@%d' % hi:>6s}")
for k in sorted((k for k in res[hi] if not k.startswith("#")), key=lambda k: -res[hi][k]):
    m1, m8 = res[lo].get(k, 0) * 1e3, res[hi][k] * 1e3
    print(f"{k[:28]:28s} {m1:8.2f} {m8:8.2f} {m8 / max(m1, 1e-9):6.2f} {res[lo].get('#' + k, 0):6.0f} {res[hi].get('#' + k, 0):6.0f}")
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
