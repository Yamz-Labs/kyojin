"""Recurrent-family (gated DeltaProduct) micro profile on cuda / rocm: ms of ONE layer per phase (projections / gdp core / out projection) with the bytes floor, then the
device time of each kernel inside the core (torch.profiler). Synthetic bf16 at the geometry of a cell. usage: recur_prof_gpu.py [--T 1,2048] [--bw 200] [--n 20]"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.profiler import profile, ProfilerActivity

ap = argparse.ArgumentParser(); ap.add_argument("--T", default="1,2048"); ap.add_argument("--bw", type=float, default=200.0); ap.add_argument("--n", type=int, default=20)
a = ap.parse_args()
H, n_k, n_v, dk, dv, n_hh, ck = 3072, 24, 24, 128, 64, 3, 4
dev, dt = "cuda", torch.bfloat16
C = n_k * dk + n_k * dk * n_hh + n_v * dv * n_hh
g = torch.Generator(device=dev).manual_seed(0)
r = lambda *s: (torch.randn(*s, device=dev, generator=g) * 0.02).to(dt)
Wq, Wz, Wa, Wb, Wo = r(C, H), r(n_v * dv, H), r(n_v, H), r(n_v * n_hh, H), r(H, n_v * dv)
kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-6, conv=r(C, ck), norm=torch.ones(n_v * dv, device=dev), A_log=torch.zeros(n_v, device=dev), dt_bias=torch.zeros(n_v, device=dev),
          gate_act="silu", n_hh=n_hh, gate_first=False, dtype=dt)


def tm(f):
    for _ in range(3): f()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); s.record()
    for _ in range(a.n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / a.n


for T in [int(x) for x in a.T.split(",")]:
    x = r(T, H); st = {}
    proj = lambda: (x @ Wq.T, x @ Wz.T, x @ Wa.T, x @ Wb.T)
    mixed, zz, ao, bo = proj(); ao, bo = ao.float(), bo.float()
    core = lambda: gdp(mixed, zz, ao, bo, st, **kw)
    core(); out = r(T, n_v * dv)
    rows = {"proj(qkv,z,a,b)": (tm(proj), (Wq.numel() + Wz.numel() + Wa.numel() + Wb.numel()) * 2), "core(conv+gate+rec+norm)": (tm(core), T * (C + n_v * dv) * 2 + st["S"].numel() * 8),
            "out_proj": (tm(lambda: out @ Wo.T), Wo.numel() * 2)}
    tot = sum(v[0] for v in rows.values())
    print(f"== T={T} one layer: total {tot:.3f} ms ({torch.cuda.get_device_name()})")
    for k, (ms, by) in rows.items():
        print(f"  {k:28s} {ms:8.3f} ms  bytes {by / 1e6:8.2f} MB  BW-floor {by / (a.bw * 1e9) * 1e3:7.3f} ms")
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5): core()
        torch.cuda.synchronize()
    for e in sorted((e for e in p.key_averages() if e.device_time_total > 0), key=lambda e: -e.device_time_total)[:6]:
        print(f"    core kernel {e.device_time_total / 5e3:8.3f} ms  {e.key[:70]}")
