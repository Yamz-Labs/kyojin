#!/usr/bin/env python3
"""The compass: how close the SERVED matrix product is to the hardware, per weight format x rows, on this card. No model needed, about one minute.
  levers.py TREE [--fmts a,b] [--ms 1,8,16,64,512,2048,8192] [--shape KxN]      (run under gpulock; TREE = a checkout with its built extension)
percent = best possible time / measured time; best possible = max(stored bytes / bandwidth, 2 M K N / matmul peak). Both limits are measured here:
bandwidth = fastest one-row read of any format, peak = plain fp16 matmul. A low percent = a lever for every model of that format on that card."""
import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
A = ap.add_argument
A('tree')
A('--fmts', default='nvfp4,mxfp4,exl3k3,exl3k4,q8_0,q6_k,q5_k,q4_k,iq4_xs,q3_k,q2_k,iq2_xxs')
A('--ms', default='1,8,16,64,512,2048,8192')
A('--shape', default='5120x17408')
A('--lane', default='')
a = ap.parse_args()
T = os.path.expanduser(a.tree)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [T, T + '/tools', HERE]
import numpy as np

import few_rows_bench as B
from foreign_synth import random_blocks

try:
    import mlx.core as mx
    be = B.Mlx()
except ImportError:
    import torch
    mx, be = None, B.Torch()
K, N = map(int, a.shape.split('x'))
MS = [int(m) for m in a.ms.split(',')]
rng = np.random.default_rng(0)
SEC = .12


def copies(nb):
    return max(2, min(10, 500 * 2 ** 20 // nb))


def gguf(fmt):
    b = random_blocks(fmt.upper(), N, K, rng)
    nb = b.nbytes
    if mx:
        from kyojin_core.ext.mlx import foreign_gguf as GF, foreign_linear as FL
        L = [FL.ForeignLinear(GF.to_pack(fmt.upper(), b, K)) for _ in range(copies(nb))]
        return L, nb, L[0].dev.route
    from kyojin_core.backends import foreign_quant_kernels as FQ, linear_route as LR
    C = []
    for _ in range(copies(nb)):
        w = type('W', (), dict(fmt=fmt, shape=(N, K), nbytes=nb, view=lambda s: b))()
        C.append(lambda x, w=w: FQ.linear(be.owner, x, w))
    return C, nb, lambda m: LR.route(fmt, m, FQ._GEMV_MAXM, FQ._KQ_GEMV_FN, ())


def peak():
    """best plain fp16 matmul over prompt shapes: one shape alone read 96 TFLOP/s on an M5 Ultra whose served MLP runs above 116"""
    best = 0
    for M, k, n in ((4096, 8192, 8192), (8192, 6656, 19968)):
        if mx:
            w = mx.random.normal((k, n)).astype(mx.float16)
            mx.eval(w)
        else:
            w = torch.randn(k, n, device='cuda').half()
        best = max(best, 2 * M * k * n / (be.time([lambda x: x @ w], be.rows(M, k), .4) * 1e-6) / 1e12)
        w = None
    return best


t0 = time.time()
P, R = peak(), []
for f in a.fmts.split(','):
    C = one = None
    try:
        if f[:4] == 'exl3' or f in ('nvfp4', 'mxfp4'):
            one, nb, route = be.linear(f, K, N)
            C = [one] + [be.linear(f, K, N)[0] for _ in range(copies(nb) - 1)]
        else:
            C, nb, route = gguf(f)
        us = [be.time(C, be.rows(m, K), SEC) for m in MS]
        R.append((f, nb, us, [str(route(m)) for m in MS]))
    except Exception as e:  # noqa: BLE001
        print(f'{f}: SKIP {type(e).__name__} {str(e)[:150]}', flush=True)
        if '--trace' in os.environ.get('LEVERS', ''): raise
    C = one = None
    if hasattr(be, 'owner'):
        be.owner.__dict__.clear()
        torch.cuda.empty_cache()
if not R:
    sys.exit('nothing measured')
P = max(P, *(2 * m * K * N / u / 1e6 for _, _, us, _ in R for m, u in zip(MS, us)))      # the limit is never under what a served product reaches
BW = max(nb / us[0] / 1e3 for _, nb, us, _ in R)
print(f'== {a.lane or be.name}  peak {P:.1f} TFLOP/s  bandwidth {BW:.0f} GB/s  {K}x{N}  {time.time() - t0:.0f}s')
print(f'{"format":9}' + ''.join(f'{m:>7}' for m in MS) + '   % of the hardware limit')
for f, nb, us, ro in R:
    pc = [100 * max(nb / BW / 1e3, 2 * m * K * N / P / 1e6) / u for m, u in zip(MS, us)]
    print(f'{f:9}' + ''.join(f'{p:7.0f}' for p in pc) + '   ' + ' '.join(dict.fromkeys(ro)))
    with open(HERE + '/levers.jsonl', 'a') as h:
        h.write(json.dumps(dict(t=time.time(), lane=a.lane, tree=os.path.basename(T), fmt=f, K=K, N=N, ms=MS, us=us, pct=pc, peak=P, bw=BW)) + '\n')
