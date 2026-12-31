"""GPU check of the decode-glue Triton fusions (kyojin_core/backends/glue_triton.py) against the unfused torch references of tests/ernie55/test_glue_fuse.py.

  GPU box (real triton, ROCm gfx1151 / CUDA):  python tools/glue_gpu_check.py
  CPU dry run (numpy triton shim):             python tools/glue_gpu_check.py --cpu

Prints ONE JSON line {op: {max_abs_err, ok, fused_us, ref_us, launches_fused, launches_ref}}; exit 1 on any mismatch.
Tolerance per case: |fused - ref| <= atol + rtol * max|ref|, with
  fp32 : rtol 2e-5 (atol 1e-6)   - SiTU / rope (fp32 math, one rounding vs per-primitive rounding)
  fp16 : rtol 2e-3 (atol 2e-3)   - rope on fp16 output
  bf16 : rtol 2e-2 (atol 1e-3)   - SiTU on bf16 (reference rounds every primitive, the kernel once), rope on bf16
  moe_combine: reproduces index_add_ rounding exactly -> allow 1 ulp only (fp32 1e-6, bf16 8e-3 relative)
  seg_bounds and the latent half of mla_kv_prep: exact (tolerance 0).
Small tensors only (< 2 GB GPU memory). launches_* = CUDA/HIP kernel launches counted by torch.profiler (null on --cpu).
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

TOL = {torch.float32: (1e-6, 2e-5), torch.float16: (2e-3, 2e-3), torch.bfloat16: (1e-3, 2e-2)}
TOL_COMBINE = {torch.float32: (0.0, 1e-6), torch.float16: (0.0, 1e-3), torch.bfloat16: (0.0, 8e-3)}


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def median_us(fn, dev, n):
    for _ in range(min(3, n)):
        fn()
    sync(dev)
    ts = []
    for _ in range(n):
        sync(dev)
        t = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t) * 1e6)
    return statistics.median(ts)


def launches(fn, dev):
    """number of GPU kernels launched by one call (None on CPU)"""
    if dev != "cuda":
        return None
    from torch.profiler import ProfilerActivity, profile
    fn()
    sync(dev)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        sync(dev)
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


def err_of(a, b, atol, rtol):
    """(max abs error, within tolerance) for tensors of equal shape"""
    if a.shape != b.shape:
        return float("inf"), False
    if a.numel() == 0:
        return 0.0, True
    d = (a.float() - b.float()).abs().max().item()
    return d, d <= atol + rtol * b.float().abs().max().item()


# ------------------------------------------------------------------ cases: each returns (fused_fn, ref_fn, compare_fn)
def case_combine(glue, dev, dtype, wdt, T=3, K=5, D=40, E=9):
    g = torch.Generator().manual_seed(5)
    sel = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)])
    w = torch.rand(T, K, generator=g).to(wdt).to(dev)
    flat = sel.reshape(-1).tolist()
    order = sorted(range(T * K), key=lambda i: (flat[i], i))
    ys = torch.randn(T * K, D, generator=g).to(dtype).to(dev)
    pos = {i: r for r, i in enumerate(order)}
    per = [sorted(range(t * K, (t + 1) * K), key=lambda i: (flat[i], i)) for t in range(T)]
    tab = torch.tensor([[[pos[i] for i in r] for r in per], [list(r) for r in per]], dtype=torch.int32, device=dev)
    idx = [torch.tensor([i // K], device=dev) for i in order]
    wf = w.reshape(-1)

    def ref():
        out = torch.zeros(T, D, dtype=dtype, device=dev)
        for r, i in enumerate(order):
            out.index_add_(0, idx[r], (ys[r:r + 1] * wf[i]).to(dtype))
        return out
    return (lambda: glue.moe_combine(ys, w, tab, T, K, dtype)), ref, TOL_COMBINE[dtype]


def _situ_ref(g, u, beta, lb):
    act = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    if lb > 0:
        u = lb * torch.tanh(u / lb)
    return act * u


def case_situ(glue, dev, dtype, lb, P=12, F=96):
    gen = torch.Generator().manual_seed(11)
    g = (torch.randn(P, F, generator=gen) * 2).to(dtype).to(dev)
    u = torch.randn(P, F, generator=gen).to(dtype).to(dev)
    return (lambda: glue.situ(g, u, 1.7, lb)), (lambda: _situ_ref(g, u, 1.7, lb)), TOL[dtype]


def case_mla(glue, dev, dtype, T=3, R=128, P=8):
    from kyojin_core.backends.torch_ref import TorchRef
    be = TorchRef()
    gen = torch.Generator().manual_seed(R)
    kva = torch.randn(T, R + P, generator=gen).to(dtype).to(dev)
    pos = torch.tensor([1000 + 7 * i for i in range(T)], device=dev)
    buf = torch.zeros(T + 4, R + P, dtype=dtype, device=dev)
    view = buf[2:2 + T]

    def fused():
        glue.mla_kv_prep(kva, pos, view, R, P, 10000.0)
        return view.clone()

    def ref():
        return torch.cat([kva[:, :R], be.rope_heads(kva[:, R:], pos, dims=P, base=10000.0, mode="norm")], -1)
    return fused, ref, TOL[dtype]


def case_rope(glue, dev, dims=64, T=3, base=10000.0):
    pos = torch.tensor([0, 1000, 70001][:T], device=dev)

    def fused():
        return torch.cat(glue.rope_cos_sin(pos, dims, base), -1)

    def ref():
        f = base ** (-2.0 * torch.arange(dims // 2, dtype=torch.float64, device=dev) / dims)
        th = pos.double()[:, None] * f[None, :]
        return torch.cat([th.cos().float(), th.sin().float()], -1)
    return fused, ref, (1e-6, 1e-6)


def run_case(op, rec, make, dev, n):
    fused, ref, (atol, rtol) = make
    a, b = fused(), ref()
    e, ok = err_of(a, b, atol, rtol)
    r = rec.setdefault(op, dict(max_abs_err=0.0, ok=True, fused_us=None, ref_us=None, launches_fused=None, launches_ref=None))
    r["max_abs_err"] = max(r["max_abs_err"], e)
    r["ok"] = r["ok"] and ok
    return fused, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="CPU dry run through the numpy triton shim")
    args = ap.parse_args()
    if args.cpu:
        from tests.tq import triton_shim
        glue = triton_shim.load_module("glue_triton")
        glue.FORCE = True
        dev, n = "cpu", 3
    else:
        assert torch.cuda.is_available(), "no GPU (use --cpu for the dry run)"
        import importlib
        glue = importlib.import_module("kyojin_core.backends.glue_triton")
        dev, n = "cuda", 50
    dts = [torch.float32, torch.float16] if args.cpu else [torch.float32, torch.bfloat16]
    rec = {}
    timed = {}   # op -> (fused, ref) of the last case, used for timing / launches

    for dt in dts:
        for wdt in (torch.float32, dt):
            timed["moe_combine"] = run_case("moe_combine", rec, case_combine(glue, dev, dt, wdt), dev, n)
    for dt in dts:
        for lb in (0.0, 2.5):
            timed["situ_cat"] = run_case("situ_cat", rec, case_situ(glue, dev, dt, lb), dev, n)

    # seg_bounds: exact integers, cases of the unit test
    ok_sb, last = True, None
    for T, nn, kbase, W, ratio, npool in [(1, 700, 572, 128, 128, 5), (1, 5, 0, 128, 0, 0), (3, 130, 3, 128, 4, 33), (2, 0, 0, 16, 8, 0)]:
        def fused(T=T, nn=nn, kbase=kbase, W=W, ratio=ratio, npool=npool):
            return glue.seg_bounds(T, nn, kbase, W, ratio, npool, dev)

        def ref(T=T, nn=nn, kbase=kbase, W=W, ratio=ratio, npool=npool):
            p = nn + torch.arange(T, dtype=torch.int64, device=dev)
            hi = (p - kbase + 1).to(torch.int32)
            lo = (p - W + 1 - kbase).clamp_(min=0).to(torch.int32)
            if ratio and npool:
                return lo, hi, ((p + 1) // ratio).clamp_(max=npool).to(torch.int32), torch.zeros_like(lo)
            return lo, hi, None, None
        a, b = fused(), ref()
        for x, y in zip(a, b):
            ok_sb = ok_sb and ((x is None) == (y is None)) and (x is None or torch.equal(x, y))
        ok_sb = ok_sb and a[0].is_contiguous() and a[1].is_contiguous()
        last = (fused, ref)
    rec["seg_bounds"] = dict(max_abs_err=0.0 if ok_sb else float("inf"), ok=ok_sb, fused_us=None, ref_us=None, launches_fused=None, launches_ref=None)
    timed["seg_bounds"] = last

    for dt in dts:
        timed["mla_kv_prep"] = run_case("mla_kv_prep", rec, case_mla(glue, dev, dt), dev, n)
        # latent half is a pure copy: must be exact
        f, r = timed["mla_kv_prep"]
        if not torch.equal(f()[:, :128], r()[:, :128]):
            rec["mla_kv_prep"]["ok"] = False
    timed["rope_cos_sin"] = run_case("rope_cos_sin", rec, case_rope(glue, dev), dev, n)

    for op, (f, r) in timed.items():
        rec[op]["fused_us"] = round(median_us(f, dev, n), 2)
        rec[op]["ref_us"] = round(median_us(r, dev, n), 2)
        rec[op]["launches_fused"] = launches(f, dev)
        rec[op]["launches_ref"] = launches(r, dev)
        rec[op]["max_abs_err"] = float(rec[op]["max_abs_err"])
    print(json.dumps(rec))
    return 0 if all(v["ok"] for v in rec.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
