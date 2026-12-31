"""small_linear vs the cuBLAS path (x.to(bf16) @ w.T).to(fp32) for fp32 decode rows x bf16 weights (synthetic, no model load):
CUDA-graph replay, us per call, per (N, K) shape. usage: python tools/bench_small_linear.py [--T 1] [--n 300] [--shapes 24x2304,32x2304,...]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends.cuda import glue_small as GS

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=1)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--shapes", default="24x2304,32x2304,48x2304,64x2304,96x2304,128x2304,256x2304,32x5120,64x5120,128x5120")
a = ap.parse_args()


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


for s in a.shapes.split(","):
    N, K = (int(v) for v in s.split("x"))
    x = torch.randn(a.T, K, device="cuda")
    w = (torch.randn(N, K, device="cuda") / K ** 0.5).bfloat16()
    ref = (x.double().to(torch.bfloat16).double() @ w.double().T).to(torch.bfloat16).float()
    cub = lambda: (x.to(torch.bfloat16) @ w.T).to(torch.float32)
    sml = lambda: GS.small_linear(x, w)
    ulp = lambda y: int((y != ref).sum())
    fl = (N * K * 2 + a.T * K * 4) / 857e3
    print("BENCH T=%d N=%4d K=%5d  cublas %.2f us  small %.2f us  (bytes floor %.2f)  outputs != fp64-sum ref: cublas %d small %d / %d" % (
        a.T, N, K, graph_us(cub, a.n), graph_us(sml, a.n), fl, ulp(cub()), ulp(sml()), a.T * N), flush=True)
