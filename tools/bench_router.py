"""sigmoid top-8 router (ext/csrc/router_topk.cu) microbench, synthetic Inkling2 shape (no model load): CUDA-graph replay,
us per call for each .so given (e.g. builds with -DEPB=8/4/2/1), plus a bitwise check of sel / wt against the first .so.
usage: python tools/bench_router.py SO [SO ...] [--T 1] [--E 128] [--D 2304] [--n 300]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends.rocm.kernels.router_topk import RouterTopk

ap = argparse.ArgumentParser()
ap.add_argument("so", nargs="+")
ap.add_argument("--T", type=int, default=1)
ap.add_argument("--E", type=int, default=128)
ap.add_argument("--D", type=int, default=2304)
ap.add_argument("--n", type=int, default=300)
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


torch.manual_seed(0)
xs = [torch.randn(a.T, a.D, device="cuda") for _ in range(64)]
R = torch.randn(a.E, a.D, device="cuda") / a.D ** 0.5
bias = torch.randn(a.E, device="cuda") * 0.1
Rt = R.clone(); Rt[a.E // 2:] = R[:a.E // 2]                   # ties: duplicated rows, no bias -> equal keys, lowest expert index wins
cases = [(R, bias), (Rt, None), (R * 50, None)]                # (R * 50: saturated sigmoids, many keys == 1.0)
fl = (a.E * a.D * 4 + a.T * a.D * 4) / 857e3
ref = None
for so in a.so:
    r = RouterTopk(dict(D=a.D, E=a.E, K=8), so)
    outs = [r.route(x, Rc, bc, scale=2.5)[:2] for Rc, bc in cases for x in xs]
    same = "" if ref is None else "  sel/wt bitwise vs first (%d routes, ties incl.): %s" % (
        len(outs), all(torch.equal(p[0], q[0]) and torch.equal(p[1], q[1]) for p, q in zip(ref, outs)))
    ref = ref or outs
    print("BENCH T=%d E=%d D=%d %-40s %.2f us  (bytes floor %.2f)%s" % (a.T, a.E, a.D, os.path.basename(so), graph_us(lambda: r.route(xs[0], R, bias, scale=2.5), a.n), fl, same), flush=True)
