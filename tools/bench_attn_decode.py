#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Op microbench: one-row (T=1) GQA flash-decode (triton_gqa.attn_decode_static) over a static fp16 KV, any torch GPU (ROCm / CUDA).
Reports ms per call and the effective HBM read rate (K+V bytes of the live prefix / ms) against --bw-gbs, per context and per (split, bn, num_warps).
usage: python tools/bench_attn_decode.py --heads 16 --kv 2 --hd 256 --cap 40960 --pos 2047,32767 --sweep"""
from __future__ import annotations

import argparse, itertools, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from kyojin_core.backends import triton_gqa as tg  # noqa: E402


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
    ap.add_argument("--pos", default="2047,32767")
    ap.add_argument("--bw-gbs", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--sweep", action="store_true", help="grid over split, bn, num_warps")
    ap.add_argument("--check", action="store_true", help="compare with torch SDPA")
    a = ap.parse_args()
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    K = torch.randn(a.kv, a.cap, a.hd, device=dev, dtype=torch.float16, generator=g)
    V = torch.randn(a.kv, a.cap, a.hd, device=dev, dtype=torch.float16, generator=g)
    q = torch.randn(1, a.heads * a.hd, device=dev, dtype=torch.float32, generator=g)
    kn = torch.randn(1, a.kv * a.hd, device=dev, dtype=torch.float32, generator=g)
    vn = torch.randn(1, a.kv * a.hd, device=dev, dtype=torch.float32, generator=g)
    cfgs = list(itertools.product((64, 128, 256, 512), (16, 32, 64), (2, 4, 8))) if a.sweep else [(None, None, None)]  # None = the engine's own defaults
    for pos in [int(x) for x in a.pos.split(",")]:
        p = torch.tensor([pos], device=dev, dtype=torch.int32)
        byt = 2 * a.kv * (pos + 1) * a.hd * 2
        res = []
        for split, bn, nw in cfgs:
            if split and tg.triton.cdiv(a.cap, tg.attn_split_for(a.cap, split)) > tg._MAX_NS:
                continue
            fn = lambda: tg.attn_decode_static(q, kn, vn, p, K, V, a.heads, a.kv, a.hd, fold=True, split=split, bn=bn, num_warps=nw)
            try:
                ms = bench(fn, a.reps)
            except Exception as e:  # noqa: BLE001 - a config can exceed shared memory / registers
                print(f"pos {pos} split {split} bn {bn} nw {nw} FAIL {type(e).__name__}")
                continue
            res.append((ms, split, bn, nw))
        res.sort()
        for ms, split, bn, nw in res[: (8 if a.sweep else 1)] + ([r for r in res if r[1:] == (128, 32, 4)] if a.sweep else []):
            gb = byt / ms / 1e6
            print(f"pos {pos:6d} split {split or 'dflt'!s:>4} bn {bn or 'dflt'!s:>4} nw {nw or 'dflt'} : {ms*1e3:8.1f} us  {gb:6.1f} GB/s" + (f"  ({100*gb/a.bw_gbs:.0f}% of {a.bw_gbs:.0f})" if a.bw_gbs else ""))
        if a.check:
            n = pos + 1
            kk = K[:, :n].float().repeat_interleave(a.heads // a.kv, 0)
            vv = V[:, :n].float().repeat_interleave(a.heads // a.kv, 0)
            qq = q.view(a.heads, 1, a.hd)
            ref = torch.softmax(qq @ kk.transpose(1, 2) * a.hd ** -0.5, -1) @ vv
            ms, split, bn, nw = res[0]
            out = tg.attn_decode_static(q, kn, vn, p, K, V, a.heads, a.kv, a.hd, fold=True, split=split, bn=bn, num_warps=nw)
            print("max abs err vs fp32 ref (pos row of folded kv included):", (out.view(a.heads, 1, a.hd) - ref).abs().max().item())


if __name__ == "__main__":
    main()
