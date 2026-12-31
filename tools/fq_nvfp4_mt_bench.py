"""NVFP4 fq GEMV multi-row microbench: ms and % of the read floor per row count M = 1..16 on the dense shapes of a 4-bit pack
(synthetic packed bytes: timing only; with --check every row must equal its one-row call bitwise and pass the dequant oracle).
  python tools/fq_nvfp4_mt_bench.py [--M 1,2,4,8,16] [--bw 936] [--shapes 6656x4096,6656x19968,19968x6656,6656,1024]"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

from kyojin_core.ext import load_ext


def bench_us(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1e3 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", default="1,2,4,8,16")
    ap.add_argument("--bw", type=float, default=936.0, help="HBM read floor GB/s")
    ap.add_argument("--shapes", default="6656x4096,6656x19968,19968x6656,6656x1024")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gs", type=float, default=0.5)
    a = ap.parse_args()
    ext = load_ext()
    g = torch.Generator().manual_seed(3)
    for shp in a.shapes.split(","):
        if "x" in shp:
            K, N = (int(v) for v in shp.split("x"))
        else:
            K, N = (int(v) for v in shp.split(","))
        packed = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.uint8).cuda()
        scales = torch.randint(0, 126, (N, K // 16), generator=g, dtype=torch.uint8).cuda()
        wbytes = N * (K // 2 + K // 16)
        ms_by_m = {}
        for M in [int(m) for m in a.M.split(",")]:
            x = torch.randn(M, K, generator=g).half().cuda()
            qb = ext.fq_q8_scratch(0, M, K)
            ext.fq_quant_q8_1_rows(x, qb)
            out = torch.empty(M, N, dtype=torch.float16, device="cuda")
            us = bench_us(lambda: ext.fq_gemv_nvfp4(x, packed, scales, a.gs, out))
            ms_by_m[M] = us / 1e3
            fl = wbytes / a.bw / 1e3
            print(f"nvfp4 K={K:6d} N={N:6d} M={M:2d} {wbytes/1e6:7.1f} MB {us:8.1f} us floor {fl:7.1f} us {100*fl/us:5.1f}%", flush=True)
            if a.check:
                if M == 1:
                    row1 = out[0].clone()
                    w16 = torch.empty((N, K), dtype=torch.float16, device="cuda")
                    ext.fq_dequant_nvfp4(packed, scales, a.gs, w16)
                    ref = (x[0].float() @ w16.float().T)
                    err = float((out[0].float() - ref).norm() / ref.norm())
                    print(f"   check M=1 oracle rel err {err:.3e}", flush=True)
                else:
                    rows = torch.empty(M, N, dtype=torch.float16, device="cuda")
                    for r in range(M):
                        ext.fq_gemv_nvfp4(x[r:r + 1].contiguous(), packed, scales, a.gs, rows[r:r + 1])
                    same = torch.equal(out, rows)
                    print(f"   check M={M} bitwise equal to one-row calls: {same}", flush=True)
        del packed, scales


if __name__ == "__main__":
    main()
