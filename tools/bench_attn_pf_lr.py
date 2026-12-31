"""Microbench of the ROCm low-rank rel-bias + sink prefill attention kernel (attn_relbias_sink_pf_lr.hip) at real model shapes.

Times the HIP launch only (inputs prepared once), local (SWA) and global layers, and reports useful causal FLOPs (QK + PV, no masked waste),
% of the theoretical WMMA peak and of a measured fp16 GEMM peak (torch.mm, hipBLASLt). Per-chunk total = n_global * global + n_local * local.
Usage: python tools/bench_attn_pf_lr.py [--T 8192] [--nh 24] [--nkv 8] [--win 1024] [--ext 1024] [--n-global 8] [--n-local 40] [--peak-tf 59.4]
INK2_ATTN_PF_LR_SO=<path> selects another build of the kernel; --so a.so,b.so times several builds interleaved in one process (A/B/A/B, min of --rounds).
"""
import argparse
import ctypes

import torch


def useful_flops(T, N, pos0, kstart, nh, hd, swa, win):
    i = torch.arange(T, dtype=torch.float64) + pos0 - kstart                 # dist of key 0 for each row
    keys = (i + 1).clamp(max=N)
    if swa:
        keys = keys.clamp(max=win)
    return 4.0 * nh * hd * keys.sum().item()


def time_ms(fn, iters):
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--pos0", type=int, default=0)
    ap.add_argument("--nh", type=int, default=24)
    ap.add_argument("--nkv", type=int, default=8)
    ap.add_argument("--win", type=int, default=1024)
    ap.add_argument("--ext", type=int, default=1024)
    ap.add_argument("--n-global", type=int, default=8)
    ap.add_argument("--n-local", type=int, default=40)
    ap.add_argument("--peak-tf", type=float, default=59.4)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--so", default="", help="comma list of kernel builds: interleaved A/B timing (no check)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gemm", type=int, default=1, help="1: also measure the fp16 GEMM peak (8192^3 torch.mm)")
    ap.add_argument("--check", type=int, default=1, help="1: compare against the Triton kernel on a 1024-row slice")
    a = ap.parse_args()
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as A
    lib = A._hip_lr_lib()
    assert lib is not None, "HIP kernel did not build / load"
    hd, rk = 128, 16
    g = torch.Generator().manual_seed(3)
    T, N = a.T, a.pos0 + a.T
    q = (torch.randn(T, a.nh, hd, generator=g) * 0.7).half().cuda()
    k = torch.randn(a.nkv, N, hd, generator=g).half().cuda()
    v = torch.randn(a.nkv, N, hd, generator=g).half().cuda()
    R = (torch.randn(T, a.nh, rk, generator=g) * 0.7).cuda()
    tbl = (torch.randn(rk, a.ext, generator=g) * 0.2).cuda()
    sinks = torch.randn(T, a.nh, generator=g).cuda()
    tbt = tbl.t().contiguous()
    hi16 = tbt.half()
    tblT = torch.stack([hi16, (tbt - hi16.float()).half()]).contiguous()
    out = torch.empty(T, a.nh, hd, dtype=torch.float32, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    if a.so:
        libs = []
        for path in a.so.split(","):
            L = ctypes.CDLL(path)
            L.attn_pf_lr_launch.argtypes = lib.attn_pf_lr_launch.argtypes
            L.attn_pf_lr_launch.restype = ctypes.c_int
            libs.append((path.rsplit("/", 1)[-1], L))
        best = {}
        for _ in range(a.rounds):
            for nm, L in libs:
                for name, swa in (("local", 1), ("global", 0)):
                    def run(L=L, swa=swa):
                        assert L.attn_pf_lr_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), R.data_ptr(), tblT.data_ptr(), sinks.data_ptr(), out.data_ptr(),
                                                   T, N, a.pos0, 0, hd ** -0.5, a.nh, a.nkv, a.win, a.ext, swa, stream) == 0
                    ms = time_ms(run, a.iters)
                    best[nm, name] = min(best.get((nm, name), 1e9), ms)
        fl = a.n_global * useful_flops(T, N, a.pos0, 0, a.nh, hd, False, a.win) + a.n_local * useful_flops(T, N, a.pos0, 0, a.nh, hd, True, a.win)
        for nm, _ in libs:
            tot = a.n_global * best[nm, "global"] + a.n_local * best[nm, "local"]
            print(f"{nm:12s} local {best[nm, 'local']:7.3f} ms  global {best[nm, 'global']:7.3f} ms  chunk {tot:6.1f} ms = {100 * fl / a.peak_tf / 1e9 / tot:5.1f}% of the {a.peak_tf} TF floor")
        return
    res = {}
    for name, swa in (("local", 1), ("global", 0)):
        def run(swa=swa):
            rc = lib.attn_pf_lr_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), R.data_ptr(), tblT.data_ptr(), sinks.data_ptr(), out.data_ptr(),
                                       T, N, a.pos0, 0, hd ** -0.5, a.nh, a.nkv, a.win, a.ext, swa, stream)
            assert rc == 0
        ms = time_ms(run, a.iters)
        fl = useful_flops(T, N, a.pos0, 0, a.nh, hd, bool(swa), a.win)
        res[name] = (ms, fl)
        print(f"{name:6s} T={T} N={N}: {ms:8.3f} ms  useful {fl / 1e12:.3f} TFLOP  {fl / ms / 1e9:6.2f} TF/s  {100 * fl / ms / 1e9 / a.peak_tf:5.1f}% of {a.peak_tf} TF")
        if a.check:
            Tc = min(T, 1024)
            r0 = a.pos0 + T - Tc                                                # the last Tc rows (longest contexts)
            args = (q[T - Tc:], k, v, R[T - Tc:], tbl, sinks[T - Tc:], r0, 0, bool(swa), a.win, a.ext)
            tri = A.attn_prefill_lr_triton(*args)
            hip = A.attn_prefill_lr(*args)
            print(f"        check last {Tc} rows vs Triton: max|diff| {(hip - tri).abs().max().item():.2e}")
    tot = a.n_global * res["global"][0] + a.n_local * res["local"][0]
    fl = a.n_global * res["global"][1] + a.n_local * res["local"][1]
    floor = fl / a.peak_tf / 1e9
    print(f"chunk ({a.n_global} global + {a.n_local} local): {tot:.1f} ms, floor@{a.peak_tf} TF {floor:.1f} ms = {100 * floor / tot:.1f}% of floor")
    if a.gemm:
        x = torch.randn(8192, 8192, dtype=torch.float16, device="cuda")
        y = torch.randn(8192, 8192, dtype=torch.float16, device="cuda")
        ms = time_ms(lambda: torch.mm(x, y), 5)
        tf = 2 * 8192 ** 3 / ms / 1e9
        print(f"fp16 GEMM 8192^3 torch.mm: {ms:.2f} ms = {tf:.1f} TF/s (measured peak); chunk floor at it {fl / tf / 1e9:.1f} ms = {100 * fl / tf / 1e9 / tot:.1f}%")


if __name__ == "__main__":
    main()
