"""Mac decode weight-read microbench: ONE row (x [1, K]) through every weight-format family on SYNTHETIC tensors at real shapes.

Prints per case: us per call, GB/s of weight bytes, % of the measured read ceiling (roofline `read`, default 1000 GB/s, --ceiling).
Methodology: ncopy distinct weights (>= --mib MiB in total, default 2048, so the SLC cannot hold them) are called back to back, each call
depending on the previous one through one fused clip+add (the real decode has data dependencies too); one eval per rep, median of --reps.
`net` subtracts the same chain on a tiny weight of the same format (launch + dependency overhead): it is the kernel time.
usage (ALWAYS under the lock): ~/work/locks/gpulock mac python tools/bench_gemv_mac.py [--only SUBSTR] [--fmt a,b] [--json FILE]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mlx.core as mx

from kyojin_core.ext.mlx import foreign_pack as FP, foreign_linear as FL

rng = np.random.default_rng(0)
MINSTAT = os.environ.get("BENCH_STAT", "min") == "min"      # min over reps: other GPU users on the box only ever add time
MIN_REP_S = float(os.environ.get("BENCH_REP_S", "0.03"))
COMPILE = os.environ.get("BENCH_COMPILE", "0") != "0"


@mx.compile
def _dep(x, y):
    return mx.clip(x + y[:, :1].astype(x.dtype), -4, 4)


# ---------------------------------------------------------------- builders: (K, N) -> (callable x->y, weight bytes)
def b_affine(bits, g):
    def mk(K, N):
        w = mx.random.normal((N, K)).astype(mx.float16) * 0.05
        wq, s, bi = mx.quantize(w, group_size=g, bits=bits)
        mx.eval(wq, s, bi)
        nb = wq.nbytes + s.nbytes + bi.nbytes
        return (lambda x: mx.quantized_matmul(x, wq, s, bi, transpose=True, group_size=g, bits=bits)), nb
    return mk


def b_fp(mode, g, bits):
    def mk(K, N):
        w = mx.random.normal((N, K)).astype(mx.float16) * 0.05
        r = mx.quantize(w, group_size=g, bits=bits, mode=mode)
        mx.eval(*r)
        wq, s = r[0], r[1]
        return (lambda x: mx.quantized_matmul(x, wq, s, None, transpose=True, group_size=g, bits=bits, mode=mode)), wq.nbytes + s.nbytes
    return mk


def b_dense(dt):
    def mk(K, N):
        w = (mx.random.normal((N, K)) * 0.05).astype(dt)
        mx.eval(w)
        return (lambda x: (x.astype(dt) @ w.T).astype(mx.float16)), w.nbytes
    return mk


def b_exl3(Kb):
    def mk(K, N):
        from kyojin_core.ext.mlx.exl3_linear import Exl3Linear
        tr = mx.array(rng.integers(-32768, 32767, size=(K // 16, N // 16, 16 * Kb), dtype=np.int16))
        suh = mx.array(rng.choice([-1.0, 1.0], K).astype(np.float16))
        svh = mx.array(rng.choice([-1.0, 1.0], N).astype(np.float16))
        lin = Exl3Linear(tr, suh, svh, cb="mul1")
        mx.eval(lin._words)
        return (lambda x: lin(x)), K * N * Kb // 8
    return mk


def _pack(fmt, K, N):
    def r(*s, dt=np.uint8):
        return rng.integers(0, 256, size=s, dtype=np.uint8) if dt == np.uint8 else rng.integers(0, 2**31, size=s, dtype=np.int64).astype(np.uint32)
    if fmt in FP.FORMATS8:
        meta = np.full((N, K // 32), 0x2C00, np.uint16).view(np.float16) if fmt != "fp8" else None
        return FP.Pack(fmt, N, K, r(N, K), meta=meta, gscale=np.ones(N, np.float32))
    if fmt == "q4_k":                                          # nibble pack, 4 meta words per 256-super-block, the last = half2(d, dmin)
        meta = r(N, K // 256 * 4, dt=np.uint32) & np.uint32(0x3F3F3F3F)
        meta.reshape(N, -1, 4)[..., 3] = np.uint32(0x2C002C00)
        return FP.Pack(fmt, N, K, r(N, K // 2), meta=meta)
    if fmt in FP.FORMATSK:
        ex = {}
        if FP.K_HI_WORDS[fmt]:
            ex["hi"] = r(N, K // 32 * FP.K_HI_WORDS[fmt], dt=np.uint32)
        meta = r(N, K // 256 * FP.K_META_WORDS[fmt], dt=np.uint32) & np.uint32(0x3F3F3F3F)
        meta.reshape(N, -1, FP.K_META_WORDS[fmt])[..., -1] = np.uint32(0x2C002C00)     # the d (fp16) word: small finite
        return FP.Pack(fmt, N, K, r(N, K // 32 * FP.K_QS_BYTES[fmt]), meta=meta, extra=ex)
    if fmt == "nvfp4":
        return FP.Pack(fmt, N, K, r(N, K // 2), meta=(np.full((N, K // 32), 0x3838, np.uint16)), gscale=1.0)
    if fmt == "mxfp4":
        return FP.Pack(fmt, N, K, r(N, K // 2), meta=np.full((N, K // 32), 120, np.uint8))
    raise ValueError(fmt)


def b_foreign(fmt):
    def mk(K, N):
        p = _pack(fmt, K, N)
        lin = FL.ForeignLinear(p)
        return (lambda x: lin(x)), p.nbytes
    return mk


def b_gv32(wide, nr=None, un=None, tg=None):
    """grouped fp32-activation GEMV on a bf16 weight (mlx_gemv32): K = G * Kg total inputs, N = G * R outputs, G = 8 (the o_group of the hc-stream models)"""
    def mk(K, N):
        from kyojin_core.backends.mlx_gemv32 import group_gemv_f32acc
        G = 8
        w = (mx.random.normal((N, K // G)) * 0.05).astype(mx.bfloat16)
        mx.eval(w)
        return (lambda x: group_gemv_f32acc(x.astype(mx.float32), w, G).astype(mx.float16)), w.nbytes
    return mk


def b_fp8blk(nr=4, un=2):
    """grouped fp32-act GEMV on a block-128 scaled fp8 weight read in place (the ernie o_group: 8 x 1024 x 4096)"""
    def mk(K, N):
        from kyojin_core.backends.mlx_gemv32 import group_gemv_fp8blk
        G = 8
        w = mx.array(rng.integers(0, 127, size=(N, K // G), dtype=np.uint8))
        sc = mx.array((rng.random((N // 128, K // G // 128)) * 0.02 + 0.001).astype(np.float32))
        mx.eval(w, sc)
        return (lambda x: group_gemv_fp8blk(x.astype(mx.float32), w, sc, G, nr=nr, un=un).astype(mx.float16)), w.nbytes + sc.nbytes
    return mk


FMTS = {
    "fp8blk": b_fp8blk(), "fp8blk_n4u1": b_fp8blk(4, 1), "fp8blk_n4u4": b_fp8blk(4, 4), "fp8blk_n2u2": b_fp8blk(2, 2), "fp8blk_n2u4": b_fp8blk(2, 4),
    "aff4g32": b_affine(4, 32), "aff5g32": b_affine(5, 32), "aff6g32": b_affine(6, 32), "aff8g32": b_affine(8, 32), "aff3g32": b_affine(3, 32),
    "gv32old": b_gv32(False), "gv32w": b_gv32(True), "gv32w_n2u1": b_gv32(True, 2, 1), "gv32w_n4u1": b_gv32(True, 4, 1), "gv32w_n8u2": b_gv32(True, 8, 2), "gv32w_n4u4": b_gv32(True, 4, 4),
    "aff4g64": b_affine(4, 64), "aff8g64": b_affine(8, 64), "nvfp4": b_fp("nvfp4", 16, 4), "mxfp4": b_fp("mxfp4", 32, 4),
    "mxfp8": b_fp("mxfp8", 32, 8), "bf16": b_dense(mx.bfloat16), "f16": b_dense(mx.float16),
    "exl3k2": b_exl3(2), "exl3k3": b_exl3(3), "exl3k5": b_exl3(5),
    "g_q4_k": b_foreign("q4_k"), "g_q6_k": b_foreign("q6_k"), "g_q8_0": b_foreign("q8_0"), "g_nvfp4": b_foreign("nvfp4"),
    "g_mxfp4": b_foreign("mxfp4"), "g_fp8": b_foreign("fp8"),
}
# (K, N, tag)
for _nr in (1, 2, 4):
    for _un in (1, 2, 3, 4):
        for _tg in (64, 128, 256):
            FMTS[f"gv32w_n{_nr}u{_un}t{_tg}"] = b_gv32(True, _nr, _un, _tg)
SHAPES = {
    "generic": [(4096, 4096, "4k.4k"), (4096, 16384, "4k.16k"), (16384, 4096, "16k.4k"), (4096, 1024, "4k.1k"), (4096, 512, "4k.512")],
    "ernie": [(4096, 1024, "q_down"), (4096, 512, "kv"), (1024, 32768, "q_up"), (1024, 8192, "attn_gate"), (8192, 4096, "o_proj"),
              (4096, 2048, "sh_w1"), (2048, 4096, "sh_w2"), (4096, 512, "router")],
    "og": [(32768, 8192, "o_group"), (8 * 2048, 8 * 512, "og_small")],
    "q27": [(5120, 17408, "gate_up"), (17408, 5120, "down"), (5120, 5120, "qo"), (5120, 1024, "kv")],
}


def run_case(mk, K, N, mib, reps, ceil_gbps, ncopy=0):
    f, nb = mk(K, N)
    nc = ncopy or min(24, max(8, int(np.ceil(mib * 2**20 / nb))))
    # one callable per copy (distinct weights), built lazily from the same builder
    t_s = time.time()
    fs = [f] + [mk(K, N)[0] for _ in range(nc - 1)]
    run_case.setup_s = time.time() - t_s
    x0 = mx.random.normal((1, K)).astype(mx.float16) * 0.1

    def chain(fs_, m=1):
        x = x0
        for _ in range(m):
            for g in fs_:
                x = _dep(x, g(x))
        return x
    t = time.perf_counter()
    for _ in range(3):
        mx.eval(chain(fs))
    m = max(1, int(np.ceil(MIN_REP_S / ((time.perf_counter() - t) / 3))))          # one timed rep >= MIN_REP_S: clocks ramp, scheduler noise averages out
    t_w = time.perf_counter()
    while time.perf_counter() - t_w < 0.3:                                       # sustained warm-up
        mx.eval(chain(fs, m))
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); mx.eval(chain(fs, m)); ts.append((time.perf_counter() - t) / m)
    us = (min(ts) if MINSTAT else statistics.median(ts)) / nc * 1e6
    return us, nb, nc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default=",".join(FMTS))
    ap.add_argument("--shapes", default="generic")
    ap.add_argument("--only", default="")
    ap.add_argument("--mib", type=int, default=256)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--ceiling", type=float, default=1000.0, help="read GB/s ceiling (roofline.py read)")
    ap.add_argument("--budget", type=float, default=100.0, help="seconds, then stop (lock hold < 2 min)")
    ap.add_argument("--passes", type=int, default=1, help="repeat the whole case list (interleaves the arms against clock / neighbour drift)")
    ap.add_argument("--tiny", action="store_true", help="also time a 256x256 weight of the same format (per-call overhead, eager CPU encode included)")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = []
    t0 = time.time()
    for fm in a.fmt.split(",") * a.passes:
        if not fm:
            break
        for K, N, tag in SHAPES[a.shapes]:
            if a.only and not any(o in f"{fm}.{tag}" for o in a.only.split(",")):
                continue
            try:
                us, nb, nc = run_case(FMTS[fm], K, N, a.mib, a.reps, a.ceiling)
                ss = run_case.setup_s
                tus = run_case(FMTS[fm], 256, 256, 1, 5, a.ceiling, ncopy=24)[0] if a.tiny else 0.0
            except Exception as e:                      # a format without that shape alignment
                print(f"{fm:9s} {tag:9s} SKIP {type(e).__name__}: {str(e)[:80]}")
                continue
            net = max(us - tus, 1e-3)
            gbps, gnet = nb / us / 1e3, nb / net / 1e3
            r = dict(fmt=fm, shape=tag, K=K, N=N, bytes=nb, us=round(us, 2), tiny_us=round(tus, 2), gbps=round(gbps, 1), gbps_net=round(gnet, 1),
                     pct=round(100 * gbps / a.ceiling, 1), pct_net=round(100 * gnet / a.ceiling, 1), copies=nc)
            out.append(r)
            print(f"{fm:9s} {tag:9s} K{K:6d} N{N:6d} {nb/2**20:7.1f}MiB  {us:8.1f}us (tiny {tus:5.1f})  {gbps:6.0f} GB/s {r['pct']:5.1f}%  net {gnet:6.0f} GB/s {r['pct_net']:5.1f}%  [{nc} copies, setup {ss:.1f}s]", flush=True)
            if time.time() - t0 > a.budget:
                break
        if time.time() - t0 > a.budget:
            print("# budget reached; rerun with --fmt/--only for the rest")
            break
    if a.json:
        with open(a.json, "a") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
