#!/usr/bin/env python3
"""Op microbench (synthetic tensors at the real shapes, no model load): routed-MoE prefill experts on ROCm/CUDA.

  --fmt modelopt : ModelOpt NVFP4 experts (nibbles + e4m3 scale planes, interleaved w13), TorchRocmBackend.moe_experts (grouped WMMA kernel)
                   vs the per-expert dequant + GEMM loop (--old)
  --fmt gguf     : GGUF NVFP4 / Q8_0 bytes through moe_gguf_experts_pf (--q8 for Q8_0)
Prints ms per call (median of --iters after --warmup), useful TFLOP/s (2 * T * K * 3 * D * F / t) and % of --peak (default 59.4 TF/s fp16 WMMA, gfx1151).

  python tools/bench_moe_pf_experts.py --fmt modelopt --T 2048 --old
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _time(fn, warmup, iters):
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", choices=("modelopt", "gguf"), default="modelopt")
    ap.add_argument("--q8", action="store_true")
    ap.add_argument("--T", default="2048")
    ap.add_argument("--E", type=int, default=128)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--D", type=int, default=2304)
    ap.add_argument("--F", type=int, default=1152)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=7)
    ap.add_argument("--peak", type=float, default=59.4)
    ap.add_argument("--old", action="store_true", help="also time the previous path (modelopt: per-expert loop)")
    a = ap.parse_args()
    import torch
    g = torch.Generator().manual_seed(0)
    E, K, D, F = a.E, a.K, a.D, a.F
    dev = "cuda"
    if a.fmt == "modelopt":
        from kyojin_core.backends.modelopt_moe import TorchPacked
        from kyojin_core.graph import packed_experts as PX
        from kyojin_core.backends.torch_rocm import TorchRocmBackend

        def mk_mo(rows, k, rl):
            w = torch.randint(0, 256, (E, rows, k // 2), generator=g, dtype=torch.uint8).to(dev)
            s = torch.randint(0x28, 0x40, (E, rows, k // 16), generator=g, dtype=torch.uint8).to(dev)
            return PX.PackedExperts(w, s, "nvfp4", (torch.rand(E, generator=g) * 0.02 + 0.01).cuda(), rl)
        gu, dn = mk_mo(2 * F, D, "interleaved"), mk_mo(D, F, "concat")
        be = TorchRocmBackend(dev)
        new = lambda x, sel, wt: be.moe_experts(x, sel, wt, act="situ", n_expert=E, down=dn, gate_up=gu, beta=8.0, linear_beta=6.0)
        old = lambda x, sel, wt: PX.run(TorchPacked(), x, sel, wt, gate_up=gu, down=dn, act="situ", beta=8.0, linear_beta=6.0)
    else:
        from kyojin_core.backends.rocm.kernels import moe_gguf_experts_pf as M
        m = M.GgufMoeExpertsPF(dict(D=D, FF=F, K=K))

        def mk_gg(rows, k):
            if a.q8:
                b = torch.randint(-127, 128, (E, rows, k // 32, 34), generator=g, dtype=torch.int16).to(torch.int8).view(torch.uint8)
                b[..., :2] = (torch.rand(E, rows, k // 32, generator=g) * 0.01 + 0.002).half().view(torch.uint8).view(E, rows, k // 32, 2)
            else:
                b = torch.randint(0, 256, (E, rows, k // 64, 36), generator=g, dtype=torch.uint8)
                b[..., :4] = torch.randint(0x30, 0x40, (E, rows, k // 64, 4), generator=g, dtype=torch.uint8)
            return b.reshape(E, rows, -1).to(dev)
        gu, dn = mk_gg(2 * F, D), mk_gg(D, F)
        new = lambda x, sel, wt: m.moe(x, sel, wt, gu, dn, None, None, 8.0, 6.0, a.q8)
        old = None
    for T in (int(t) for t in a.T.split(",")):
        x = (torch.randn(T, D, generator=g) * 0.5).to(dev)
        wt, sel = torch.softmax(torch.randn(T, E, generator=g), -1).topk(K, -1)
        wt, sel = wt.to(dev), sel.int().to(dev)
        fl = 2.0 * T * K * 3 * D * F
        ms = _time(lambda: new(x, sel, wt), a.warmup, a.iters)
        line = f"{a.fmt}{'-q8' if a.q8 else ''} T={T} new {ms:.2f} ms {fl / ms / 1e9:.1f} TF/s {100 * fl / ms / 1e9 / a.peak:.1f}% of {a.peak} TF"
        if a.old and old is not None:
            mo = _time(lambda: old(x, sel.long(), wt), 1, max(3, a.iters // 2))
            line += f" | old {mo:.2f} ms {fl / mo / 1e9:.1f} TF/s | x{mo / ms:.2f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
