"""EXL3 small-M (M=1..8) linear microbench on synthetic trellis tensors at q27 shapes: us per launch (CUDA graph, rotating weight pool to defeat L2),
GB/s over the weight bytes, % of --bw, and the kernel names (CUPTI). Usage: python tools/exl3_gemm_m_bench.py [--bits 4] [--ms 1,2,4,6,8] [--pool 6]"""
import argparse, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.profiler import profile, ProfilerActivity
from exl3_gemv_bench import make, Q27
ap = argparse.ArgumentParser(); ap.add_argument("--bits", default="4"); ap.add_argument("--ms", default="1,2,4,6,8"); ap.add_argument("--pool", type=int, default=6)
ap.add_argument("--bw", type=float, default=857.0); ap.add_argument("--shapes", default="gdn_qkv,gdn_z,attn_q,mlp_gate,mlp_down")
a = ap.parse_args()
for bits in [int(b) for b in a.bits.split(",")]:
    for name in a.shapes.split(","):
        i, o = Q27[name]; pool = [make(i, o, bits, s) for s in range(a.pool)]
        byt = i * o * bits / 8 + 2 * (i + o)
        for M in [int(m) for m in a.ms.split(",")]:
            x = (torch.randn(M, i, device="cuda") * 0.3).half()
            for l in pool: l.forward(x)
            torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for l in pool: l.forward(x)
            g.replay(); torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(20): g.replay()
            ev1.record(); torch.cuda.synchronize()
            us = ev0.elapsed_time(ev1) * 1e3 / (20 * a.pool)
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                g.replay(); torch.cuda.synchronize()
            ks = collections.Counter(e.name.split("(")[0][:60] for e in p.events() if e.device_type.name == "CUDA")
            print(f"K={bits} {name:9s} {i}x{o} M={M}: {us:7.1f} us  {byt/us/1e3:6.1f} GB/s {100*byt/us/1e3/a.bw:5.1f}%  floor {byt/a.bw/1e3:6.1f} us  {dict(ks)}", flush=True)
