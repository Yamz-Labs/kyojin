"""Op microbench of the T=1 gated-DeltaProduct decode chain (conv+silu, scan, gated norm) at the Nano shape; no model load.
usage: python tools/gdp_decode_micro.py [--warps 4] [--bv 16]"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, triton
ap = argparse.ArgumentParser(); ap.add_argument("--dtype", default="float16"); ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
dt = getattr(torch, a.dtype); dev = "cuda"
NK = NV = 24; DK = 128; DV = 64; NHH = 3; CK = 4
C = 2 * NK * DK + 0
C = NK * DK + NK * NHH * DK + NV * NHH * DV
torch.manual_seed(0)
mixed = torch.randn(1, C, device=dev, dtype=dt); zz = torch.randn(1, NV * DV, device=dev, dtype=dt)
ar = torch.randn(1, NV, device=dev, dtype=dt); br = torch.randn(1, NV * NHH, device=dev, dtype=dt)
conv = torch.randn(C * CK, device=dev, dtype=dt) * .3; norm = torch.rand(DV, device=dev, dtype=dt) + .5
Al = torch.randn(NV, device=dev, dtype=torch.float32); db = torch.randn(NV, device=dev, dtype=torch.float32)
st = {"hist": torch.randn(CK - 1, C, device=dev, dtype=dt), "S": torch.randn(NV, DK, DV, device=dev) * .05}
def run():
    return gdp(mixed, zz, ar, br, st, n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=CK, eps=1e-5, conv=conv, norm=norm, A_log=Al, dt_bias=db, gate_act="silu", n_hh=NHH, gate_first=False, dtype=dt)
def bench(f, n=a.n):
    for _ in range(10): f()
    torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
    for _ in range(n): f()
    e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) / n * 1000
s0 = {k: v.clone() for k, v in st.items()}
y = run(); torch.cuda.synchronize()
print(f"gdp T=1 total: {bench(run):.1f} us (x32 layers = {bench(run) * 32 / 1000:.2f} ms)")
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(20): run()
    torch.cuda.synchronize()
for e in sorted(p.key_averages(), key=lambda e: -e.device_time_total)[:8]:
    print(f"  {e.key[:50]:50s} {e.device_time_total / e.count:8.1f} us/call n={e.count}")
st.update({k: v.clone() for k, v in s0.items()}); y1 = run().clone(); S1 = st["S"].clone()
torch.save({"y": y1.cpu(), "S": S1.cpu()}, os.environ.get("GDP_OUT", "gdp_micro_out.pt"))
