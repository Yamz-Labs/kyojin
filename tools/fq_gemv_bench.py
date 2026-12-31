"""Decode GEMV microbench for the foreign-quant K-quant kernels (fq_gemv_*_q8): ms and % of the BW floor, CUDA-graph timed, cold weight pool.

  python tools/fq_gemv_bench.py [--fmt q3_k] [--M 1,2,4] [--bw 857]   (needs the native kyojin_ext build)
Synthetic random packed bytes: timing only (use --check for the exactness diff vs the stock kernel output file)."""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

from kyojin_core.ext import load_ext

BYTES = {"q8_0": 272, "q3_k": 110, "q4_k": 144, "q5_k": 176, "q6_k": 210, "iq4_xs": 136}
SHAPES = [(4096, 12288), (12288, 4096), (4096, 4096), (4096, 1024), (4096, 28672), (14336, 4096)]  # (K, N)


def graph_us(fn, reps=4):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = 1e9
    for _ in range(5):
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) * 1000 / reps)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="q3_k")
    ap.add_argument("--M", default="1,2,4")
    ap.add_argument("--bw", type=float, default=857.0, help="GB/s floor")
    ap.add_argument("--check", action="store_true", help="relative error of every shape/M vs the fp16-dequantized matrix (x is q8_1-quantized in the kernel: ~1e-2 is a pass)")
    ap.add_argument("--pool_mb", type=int, default=512, help="cycle weights through this much memory so L2 stays cold")
    a = ap.parse_args()
    ext = load_ext()
    kern = getattr(ext, f"fq_gemv_{a.fmt}_q8")
    bb = BYTES[a.fmt]
    for K, N in SHAPES:
        wbytes = (K // 256) * bb * N
        pool = max(2, a.pool_mb * 2**20 // wbytes)
        shp = (N, K // 32, 34) if a.fmt == "q8_0" else (N, (K // 256) * bb)
        ws = [torch.randint(0, 255, shp, dtype=torch.uint8, device="cuda") for _ in range(pool)]
        if a.check and a.fmt == "q8_0":
            for w in ws:
                w[:, :, 0] = 0x47
                w[:, :, 1] = 0x24      # d = 0.01 (fp16 0x2447)
        if a.check and a.fmt == "q3_k":
            for w in ws:
                v = w.view(N, K // 256, bb)
                v[:, :, 108:110] = torch.tensor([0x47, 0x24], dtype=torch.uint8, device="cuda")   # d = 0.01 (fp16 0x2447)
        for M in [int(m) for m in a.M.split(",")]:
            x = (torch.randn(M, K, device="cuda") * 0.3).half()
            qb = ext.fq_q8_scratch(0, M, K)
            ext.fq_quant_q8_1_rows(x, qb)
            out = torch.empty(M, N, dtype=torch.float16, device="cuda")
            if a.check:
                w16 = torch.empty(N, K, dtype=torch.float16, device="cuda")
                getattr(ext, f"fq_dequant_{a.fmt}")(ws[0], w16)
                ref = x.float() @ w16.float().t()
                kern(qb, ws[0], out)
                torch.cuda.synchronize()
                print(f"  check {a.fmt} K={K} N={N} M={M} rel err {float((out.float() - ref).norm() / ref.norm()):.3e}", flush=True)
            us = graph_us(lambda: [kern(qb, w, out) for w in ws]) / pool
            fl = wbytes / a.bw / 1e3
            print(f"{a.fmt} K={K:6d} N={N:6d} M={M} {wbytes/1e6:7.1f} MB  {us:7.1f} us  floor {fl:6.1f} us  {100*fl/us:5.1f}%", flush=True)
        del ws


if __name__ == "__main__":
    main()
