"""Horizontal glue batching microbench + parity (synthetic tensors at the real shapes, no model load).
S independent loop controllers / weighted rms norms of one decode step: S single launches (control_fused x S, portable rmsnorm x S) vs the multi-stream
launches (control_fused_multi, rms_w_multi). Times are CUDA-graph replays of N back-to-back calls (the served step is graph captured), us per call set.
Parity: every stream bit-identical to its single launch; mutant: swapped stream offsets must be caught.
usage: python tools/bench_glue_hbatch.py [--D 2304] [--S 3] [--T 1] [--wdtype fp32|fp16|bf16] [--n 200]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends.rocm.kernels import glue_loop_control as LC
from kyojin_core.ext.portable_glue import try_portable_rmsnorm
from kyojin_core.graph import block_math
from kyojin_core.graph.ops import get_ops

ap = argparse.ArgumentParser()
ap.add_argument("--D", type=int, default=2304)
ap.add_argument("--S", type=int, default=3)
ap.add_argument("--T", type=int, default=1)
ap.add_argument("--wdtype", default="fp32")
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
dev = torch.device("cuda")
wdt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[a.wdtype]
g = torch.Generator(device=dev).manual_seed(0)
r = lambda *s, sc=1.0: torch.randn(*s, device=dev, generator=g) * sc
S, T, D, R = a.S, a.T, a.D, LC.R
cur_all, msg_all = r(S, T, D), r(S, T, D)                       # stream tensors as slices of one buffer (mix outputs are [Q, T, D])
curs, msgs = list(cur_all), list(msg_all)
wds = [r(R, 2 * D, sc=0.02).to(wdt) for _ in range(S)]           # separate allocations (the served per-layer weights)
wgs = [r(D, R, sc=0.1).to(wdt) for _ in range(S)]
wfs = [r(D, R, sc=0.1).to(wdt) for _ in range(S)]
nws = [r(D, sc=0.1) + 1.0 for _ in range(S)]
eps = 1e-6
scr1, scrS = torch.empty(8, R, device=dev), torch.empty(S, 8, R, device=dev)
o1 = [torch.empty(T, D, device=dev) for _ in range(S)]
oS = torch.empty(S, T, D, device=dev)
n1 = [torch.empty(T, D, device=dev) for _ in range(S)]
nS = torch.empty(S, T, D, device=dev)


def ctl_single():
    for s in range(S):
        LC.control_fused(curs[s], msgs[s], wds[s], wgs[s], wfs[s], o1[s], scr1, eps=eps)


def ctl_multi():
    LC.control_fused_multi(curs, msgs, wds, wgs, wfs, oS, scrS, eps=eps)


def rms_single():
    for s in range(S):
        n1[s].copy_(try_portable_rmsnorm(o1[s], nws[s], eps))


def rms_multi():
    LC.rms_w_multi(list(oS), nws, nS, eps)


ok = True
ctl_single(); ctl_multi(); rms_single(); rms_multi()
torch.cuda.synchronize()
for s in range(S):
    ref = block_math.loop_control(get_ops("torch"), lambda x, w: x @ w.float().T, curs[s], msgs[s], eps, wds[s], wgs[s], wfs[s])
    bc, bn = torch.equal(o1[s], oS[s]), torch.equal(n1[s], nS[s])
    print("PARITY stream %d control bitwise %s  rms bitwise %s  control vs torch ref max abs %.2e" % (s, bc, bn, (oS[s] - ref).abs().max().item()))
    ok &= bc and bn
# mutant: stream 1 / 2 exchanged in the multi call -> its outputs must differ from the singles
if S >= 3:
    LC.control_fused_multi([curs[0], curs[2], curs[1]] + curs[3:], msgs, wds, wgs, wfs, oS, scrS, eps=eps)
    torch.cuda.synchronize()
    caught = not torch.equal(oS[1], o1[1])
    print("MUTANT swapped cur streams caught:", caught)
    ok &= caught
    ctl_multi()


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


wbytes = S * (wds[0].numel() + wgs[0].numel() + wfs[0].numel()) * wds[0].element_size()
bw = 888.0
for name, f1, fS in (("control", ctl_single, ctl_multi), ("rms_w", rms_single, rms_multi)):
    t1, tS = graph_us(f1, a.n), graph_us(fS, a.n)
    fl = (wbytes if name == "control" else 0) / bw / 1e3
    print("BENCH %-8s S=%d T=%d D=%d %s: single x%d %.2f us  multi %.2f us  (%.2fx)%s" % (
        name, S, T, D, a.wdtype, S, t1, tS, t1 / tS, "  floor %.2f us (%.1f%% -> %.1f%%)" % (fl, 100 * fl / t1, 100 * fl / tS) if fl else ""))
print("RESULT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
