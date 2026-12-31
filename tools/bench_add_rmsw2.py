"""add_rmsw2 / rmsw2 microbench (synthetic, no model load): CUDA-graph replay, us per call, per num_warps.
usage: python tools/bench_add_rmsw2.py [--C 5120] [--T 1] [--n 400]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends.cuda import glue_triton as GT

ap = argparse.ArgumentParser()
ap.add_argument("--C", type=int, default=5120)
ap.add_argument("--T", type=int, default=1)
ap.add_argument("--n", type=int, default=400)
a = ap.parse_args()
x = torch.randn(a.T, a.C, device="cuda")
b = torch.randn(a.T, a.C, device="cuda").half()
w = torch.randn(a.C, device="cuda") + 1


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


fl = a.T * a.C * (4 + 2 + 4 + 4 + 2) / 888e3
ref = None
for nw in ("4", "8", "16", "32"):
    out = GT.add_rmsw2(x, b, w, 1e-6, num_warps=int(nw))
    d = "" if ref is None else "  max|dy| vs 4 warps %.1e" % float((out[1] - ref[1]).abs().max())
    ref = ref or out
    print("BENCH T=%d C=%d warps %2s: add_rmsw2 %.2f us  rmsw2 %.2f us  (bytes floor %.3f us)%s" % (
        a.T, a.C, nw, graph_us(lambda: GT.add_rmsw2(x, b, w, 1e-6, num_warps=int(nw)), a.n), graph_us(lambda: GT.rmsw2(x, w, 1e-6, num_warps=int(nw)), a.n), fl, d), flush=True)
