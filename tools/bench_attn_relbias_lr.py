#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""attention.gqa.relbias prefill: bias table materialized ([T, nh, extent] fp32 einsum + fp16 cast + attn_prefill, the CUDA path) vs kept
low-rank (attn_prefill_lr: bias = R @ tbl built per tile in the kernel). Synthetic tensors at the real prefill shapes (Inkling2: nh 24, nkv 8,
hd 128, rank 16, extent 1024; SWA window 1024 and global layers). usage: python tools/bench_attn_relbias_lr.py [--T 8192]"""
import argparse, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()
T, nh, nkv, hd, rk, ext = a.T, 24, 8, 128, 16, 1024


def t_ms(fn):
    fn(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(a.reps):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / a.reps


torch.manual_seed(0)
q = (torch.randn(T, nh, hd, device="cuda") * 0.5).half()
k = (torch.randn(nkv, T, hd, device="cuda") * 0.5).half()
v = torch.randn(nkv, T, hd, device="cuda").half()
R = torch.randn(T, nh, rk, device="cuda") * 0.3
tbl_st = torch.randn(ext, rk, device="cuda") * 0.3            # stored [extent, n_rel] (rel_bias_table reads table[:extent])
sinks = torch.randn(T, nh, device="cuda")
print("hip_lr_ok", A.hip_lr_ok(q, R, k), flush=True)
for name, swa, win in (("swa w1024", True, 1024), ("global", False, 0)):
    def mat():
        tab = torch.einsum("thr,er->the", R.float(), tbl_st[:ext])
        return A.attn_prefill(q, k, v, tab.half().contiguous(), sinks, 0, 0, swa, win, ext)

    def lr():
        return A.attn_prefill_lr(q, k, v, R, tbl_st[:ext].t().contiguous(), sinks, 0, 0, swa, win, ext)
    o_ref, o_lr = mat(), lr()
    tab64 = torch.einsum("thr,er->the", R.double(), tbl_st[:ext].double()).float().half()
    err = ((o_lr - o_ref).abs().max() / o_ref.abs().max()).item()
    tm, tl = t_ms(mat), t_ms(lr)
    tk = t_ms(lambda: A.attn_prefill(q, k, v, tab64, sinks, 0, 0, swa, win, ext))
    print(f"{name:10s} T {T}: materialized {tm:7.2f} ms (kernel alone {tk:6.2f})  low-rank {tl:7.2f} ms  x{tm / tl:4.2f}  max rel err {err:.1e}", flush=True)
if os.environ.get("SWEEP"):
    for swa, win in ((True, 1024), (False, 0)):
        tab16 = torch.einsum("thr,er->the", R.float(), tbl_st[:ext]).half().contiguous()
        tblT = tbl_st[:ext].t().contiguous()
        for bq, bn, nw in ((32, 32, 4), (64, 32, 4), (64, 64, 4), (64, 64, 8), (128, 32, 8), (128, 64, 8), (64, 32, 8), (32, 64, 4)):
            try:
                tk = t_ms(lambda: A.attn_prefill(q, k, v, tab16, sinks, 0, 0, swa, win, ext, bq=bq, bn=bn, num_warps=nw))
            except Exception as e:  # noqa: BLE001
                tk = float("nan")
            try:
                tl = t_ms(lambda: A.attn_prefill_lr(q, k, v, R, tblT, sinks, 0, 0, swa, win, ext, bq=bq, bn=bn, num_warps=nw))
            except Exception as e:  # noqa: BLE001
                tl = float("nan")
            print(f"  {'swa' if swa else 'glob'} bq {bq:3d} bn {bn:3d} w {nw}: table-kernel {tk:6.2f}  lr {tl:6.2f}", flush=True)
from kyojin_core.backends.cuda.kernels import glue_loop_misc as G  # noqa: E402
t16 = G.bias_table16(R, tbl_st, ext)
t32h = torch.einsum("thr,er->the", R.float(), tbl_st[:ext]).half()
print(f"bias_table16 vs einsum.half(): mismatching fp16 values {(t16 != t32h).sum().item()} of {t16.numel()}, max abs diff {(t16.float() - t32h.float()).abs().max().item():.1e}",
      flush=True)
tt = t_ms(lambda: G.bias_table16(R, tbl_st, ext))
te = t_ms(lambda: torch.einsum("thr,er->the", R.float(), tbl_st[:ext]).half().contiguous())
print(f"table: einsum fp32 + half {te:6.2f} ms  bias_table16 {tt:6.2f} ms  floor {T * nh * ext * 2 / 857e9 * 1e3:5.2f} ms (write fp16)", flush=True)
for name, swa, win, cfg in (("swa w1024", True, 1024, (64, 64, 4)), ("global", False, 0, (128, 32, 8))):
    for c in ((32, 32, 4), cfg, (64, 64, 4), (128, 32, 8), (128, 32, 4), (64, 32, 4)):
        tk = t_ms(lambda: A.attn_prefill(q, k, v, t16, sinks, 0, 0, swa, win, ext, bq=c[0], bn=c[1], num_warps=c[2]))
        o = A.attn_prefill(q, k, v, t16, sinks, 0, 0, swa, win, ext, bq=c[0], bn=c[1], num_warps=c[2])
        o0 = A.attn_prefill(q, k, v, t16, sinks, 0, 0, swa, win, ext)
        print(f"  {name:9s} bq {c[0]:3d} bn {c[1]:3d} w {c[2]}: {tk:6.2f} ms  max rel diff vs 32/32/4 {((o - o0).abs().max() / o0.abs().max()).item():.1e}", flush=True)
