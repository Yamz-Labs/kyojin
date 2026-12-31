#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Op microbench: T=1 sparse block-top-k GQA decode (kpool_triton.gqa_sparse_decode, the QSA path past the indexer budget), any torch GPU.
usage: python tools/bench_attn_sparse_decode.py --heads 16 --kv 2 --hd 256 --budget 2048 --r 4 --pos 32767 [--sweep]"""
from __future__ import annotations

import argparse, itertools, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from kyojin_core.backends import kpool_triton as kp  # noqa: E402
from kyojin_core.graph.qsa_allow import PoolRows


def bench(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv", type=int, default=2)
    ap.add_argument("--hd", type=int, default=256)
    ap.add_argument("--cap", type=int, default=40960)
    ap.add_argument("--pos", type=int, default=32767)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    K = torch.randn(a.kv, a.cap, a.hd, device=dev, dtype=torch.float16, generator=g)
    V = torch.randn(a.kv, a.cap, a.hd, device=dev, dtype=torch.float16, generator=g)
    q = torch.randn(1, a.heads, a.hd, device=dev, dtype=torch.float16, generator=g)
    nb = a.budget // a.r
    top_p = torch.randperm(a.pos // a.r, device=dev, generator=g)[:nb].sort().values.reshape(1, nb)
    valid = torch.ones(1, nb, device=dev, dtype=torch.bool)
    pos = torch.tensor([a.pos], device=dev, dtype=torch.int32)
    allow = PoolRows(top_p=top_p, valid_p=valid, pos=pos, k=a.r, select_tail=True)
    byt = 2 * a.kv * (a.budget + a.r) * a.hd * 2
    cfgs = list(itertools.product((16, 32, 64, 128, 256), (2, 4, 8))) if a.sweep else [(64, 4)]
    res = []
    for ch, nw in cfgs:
        if ch % a.r:
            continue
        fn = lambda: kp.gqa_sparse_decode(q, K, V, allow.top_p, allow.valid_p, allow.pos, allow.k, allow.select_tail, a.hd ** -0.5, num_warps=nw)
        try:
            res.append((bench(fn, a.reps), ch, nw))
        except Exception as e:  # noqa: BLE001
            print(f"CH {ch} nw {nw} FAIL {type(e).__name__}")
    res.sort()
    for ms, ch, nw in res[:8] + ([r for r in res if r[1:] == (64, 4)] if a.sweep else []):
        print(f"CH {ch:4d} nw {nw} : {ms*1e3:8.1f} us  {byt/ms/1e6:6.1f} GB/s")
    if a.check:
        ref = kp.gqa_sparse_decode(q, K, V, allow.top_p, allow.valid_p, allow.pos, allow.k, allow.select_tail, a.hd ** -0.5)
        ch, nw = res[0][1:]
        out = kp.gqa_sparse_decode(q, K, V, allow.top_p, allow.valid_p, allow.pos, allow.k, allow.select_tail, a.hd ** -0.5, num_warps=nw)
        print("max abs diff vs default config:", (out.float() - ref.float()).abs().max().item())


if __name__ == "__main__":
    main()
