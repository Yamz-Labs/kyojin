"""ROCm micro: hc_down (gfx11.5 WMMA prefill down projection) ms/call, old vs new source, no model load.

Compiles the old and new hc_down.hip sources for the Qwen4 shape (R, D, hc, rank), checks the outputs are BIT-IDENTICAL
(torch.equal on the fp16 down rows AND the fp32 post), times both (events, 3x20 reps, min), and reports the extra
defines sweep. Shapes/strides: normed [R, hc*D] fp16, proj [rank + hc, hc*D] fp16.

  python tools/hc_down_micro.py [--R 2048] [--D 2048] [--hc 4] [--rank 256] [--old PATH] [--new PATH] [--variants ...]
"""
import argparse
import ctypes
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _build(src_path, dd, hs, rank, extra, dev):
    from kyojin_core.ext import jit
    return jit.hip_kernel(src_path, ["-ffp-contract=off", f"-DDD={dd}", f"-DHS={hs}", f"-DRANK={rank}", *extra], "hc_down_micro", "hc_down", dev)


def _call(fn, normed, proj, hc, rank, bm, bn1, gx=None):
    import torch

    from kyojin_core.ext import jit
    R, K = normed.shape
    t = torch.empty((R, rank), dtype=torch.float16, device=normed.device)
    post = torch.empty((R, hc), dtype=torch.float32, device=normed.device)
    P = ctypes.c_void_p
    args = [P(normed.data_ptr()), P(proj.data_ptr()), P(t.data_ptr()), P(post.data_ptr()), ctypes.c_int(R), ctypes.c_int(K), P(0), P(0)]
    jit.launch("hip", fn, (gx or (rank + hc + bn1 - 1) // bn1, (R + bm - 1) // bm), 256, args)
    return t, post


def _ms(fn, reps):
    import torch
    fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            fn()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / reps)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=2048)
    ap.add_argument("--D", type=int, default=2048)
    ap.add_argument("--hc", type=int, default=4)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--old", default="")
    ap.add_argument("--new", default="")
    ap.add_argument("--variants", default="")
    a = ap.parse_args()
    import torch
    from kyojin_core.ext.hc_fn import hc_down_hip as HD
    old_src = a.old or HD._SRC
    R, hc, D, rank = a.R, a.hc, a.D, a.rank
    bm = HD._bm(R, rank)
    g = torch.Generator(device="cuda").manual_seed(7)
    normed = torch.randn(R, hc * D, device="cuda", generator=g).half()
    proj = (torch.randn(rank + hc, hc * D, device="cuda", generator=g) * 0.02).half()
    di = torch.nn.functional.linear(normed, proj).float()
    t_ref = torch.nn.functional.silu(di[:, :rank] / hc).half()
    p_ref = 2.0 * torch.sigmoid(di[:, rank:] / hc)

    fn_o = _build(old_src, D, hc, rank, [f"-DBM1={bm}", "-DNBUF=1", "-DPF=1"], "cuda")
    gx_o = (rank + hc + 127) // 128
    to, po = _call(fn_o, normed, proj, hc, rank, bm, 128, gx_o)
    ms_o = _ms(lambda: _call(fn_o, normed, proj, hc, rank, bm, 128, gx_o), a.reps)
    print(f"{'old ' + os.path.basename(old_src):28s} {ms_o:7.3f} ms  vs torch_ref max {(to.float()-t_ref.float()).abs().max():.2e}/{(po-p_ref).abs().max():.2e}", flush=True)

    if a.new:
        fn_n = _build(a.new, D, hc, rank, [f"-DBM1={bm}", "-DNBUF=1", "-DPF=1"], "cuda")
        gx_n = (rank + 127) // 128
        tn, pn = _call(fn_n, normed, proj, hc, rank, bm, 128, gx_n)
        ok = torch.equal(tn, to) and torch.equal(pn, po)
        ms_n = _ms(lambda: _call(fn_n, normed, proj, hc, rank, bm, 128, gx_n), a.reps)
        dt = float((tn.float() - t_ref.float()).abs().max())
        dp = float((pn - p_ref).abs().max())
        dpo = float((pn - po).abs().max())
        print(f"{'new ' + os.path.basename(a.new):28s} {ms_n:7.3f} ms  bit-identical-to-old={ok} (post max|d| vs old {dpo:.2e})  vs torch_ref max {dt:.2e}/{dp:.2e}", flush=True)

    for var in [v for v in a.variants.split(";") if v]:
        name, kv = var.split(":", 1)
        extra = [f"-D{k}" for k in kv.split(",") if k]
        bm_v = next((int(k.split("=")[1]) for k in kv.split(",") if k.startswith("BM1=")), bm)
        bn1 = next((int(k.split("=")[1]) for k in kv.split(",") if k.startswith("BN1=")), 128)
        try:
            src = a.new or old_src
            fn = _build(src, D, hc, rank, extra, "cuda")
            gx = (rank + (127 if src == a.new else hc + 127)) // bn1 if bn1 == 128 else (rank + (hc if src != a.new else 0) + bn1 - 1) // bn1
            t, p = _call(fn, normed, proj, hc, rank, bm_v, bn1, gx)
            ok = (torch.equal(t, tn if a.new else to) and torch.equal(p, pn if a.new else po))
            ms = _ms(lambda: _call(fn, normed, proj, hc, rank, bm_v, bn1, gx), a.reps)
            print(f"{name:28s} {ms:7.3f} ms  bit-identical={ok}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{name:28s} ERR {type(e).__name__}: {str(e)[:180]}", flush=True)


if __name__ == "__main__":
    main()
