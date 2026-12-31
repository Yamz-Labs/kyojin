"""pos_scale microbench (synthetic, no model load): TorchRef 8-op chain vs glue_small.pos_scale, CUDA-graph replay of N calls, us per call.
usage: python tools/bench_pos_scale.py [--T 1] [--heads 32] [--dim 128] [--n 400]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends.cuda import glue_small as GS
from kyojin_core.backends.torch_ref import TorchRef

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=1)
ap.add_argument("--heads", type=int, default=32)
ap.add_argument("--dim", type=int, default=128)
ap.add_argument("--n", type=int, default=400)
a = ap.parse_args()
x = torch.randn(a.T, a.heads, a.dim, device="cuda")
pos = torch.arange(20000, 20000 + a.T, device="cuda")
ref = TorchRef()
f_ref = lambda: ref.pos_scale(x, pos, alpha=0.1, floor=8192.0)
f_new = lambda: GS.pos_scale(x, pos, alpha=0.1, floor=8192.0)


def graph_us(fn, n):
    fn(); torch.cuda.synchronize()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.stream(st):
        fn()
        with torch.cuda.graph(gr, stream=st):
            for _ in range(n):
                fn()
    torch.cuda.current_stream().wait_stream(st)
    gr.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = 1e30
    for _ in range(5):
        e0.record(); gr.replay(); e1.record(); torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) * 1000 / n)
    return best


eq = torch.equal(f_ref(), f_new())
t0, t1 = graph_us(f_ref, a.n), graph_us(f_new, a.n)
fl = 2 * x.numel() * 4 / 888e3
print("BENCH pos_scale T=%d [%d,%d] fp32: torch chain %.2f us  fused %.2f us (%.1fx)  bytes floor %.3f us  bitwise %s" % (a.T, a.heads, a.dim, t0, t1, t0 / t1, fl, eq))
sys.exit(0 if eq else 1)
