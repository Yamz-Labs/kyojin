"""Which kernels does one EXL3 M=1 linear launch at --bits run, and how long (CUPTI)? python tools/exl3_gemv_prof.py --bits 5 --in 5120 --out 10240"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from torch.profiler import profile, ProfilerActivity
from exl3_gemv_bench import make
ap = argparse.ArgumentParser(); ap.add_argument("--bits", type=int, default=4); ap.add_argument("--in", dest="inf", type=int, default=5120); ap.add_argument("--out", type=int, default=10240); ap.add_argument("--pool", type=int, default=8)
a = ap.parse_args()
pool = [make(a.inf, a.out, a.bits, i) for i in range(a.pool)]
x = (torch.randn(1, a.inf, device="cuda") * 0.3).half()
for l in pool: l.forward(x)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(5):
        for l in pool: l.forward(x)
    torch.cuda.synchronize()
for e in sorted(p.key_averages(), key=lambda e: -e.device_time_total)[:6]:
    print(f"{e.count:4d} calls {e.device_time/1:8.1f} us avg  {e.key[:110]}")
