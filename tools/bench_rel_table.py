"""rel-bias table microbench (synthetic, no model load): TorchRef.rel_bias_table (cuBLAS sgemm) vs glue_small.rel_table (one Triton launch),
CUDA-graph replay us per call + bitwise check, Inkling 2 shapes (H 24, NR 16, extent 1024), both table layouts and dtypes.
usage: python tools/bench_rel_table.py [--n 400]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends.cuda import glue_small as GS
from kyojin_core.backends.torch_ref import TorchRef

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=400)
a = ap.parse_args()
torch.manual_seed(0)
ref = TorchRef()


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


H, NR, E = 24, 16, 1024
for T in (1, 2, 4, 8):
    for dt in (torch.float32, torch.bfloat16):
        for lay in ("re", "er"):
            R = torch.randn(T, H, NR, device="cuda")
            tab = (torch.randn(NR, E, device="cuda") * 0.5).to(dt)
            tab = tab if lay == "re" else tab.t().contiguous()
            ok = GS.rel_table_ok(R, tab)
            want = ref.rel_bias_table(R, extent=E, table=tab)
            got = GS.rel_table(R, tab, E)
            print("BENCH T=%d%s table %s %s: torch %.2f us -> triton %.2f us  bitwise %s  max|d| %.1e" % (
                T, "" if ok else " (dispatch keeps cuBLAS)", str(dt).split(".")[-1], "[NR,E]" if lay == "re" else "[E,NR]",
                graph_us(lambda: ref.rel_bias_table(R, extent=E, table=tab), a.n), graph_us(lambda: GS.rel_table(R, tab, E), a.n),
                torch.equal(want, got), float((want - got).abs().max())), flush=True)
print("BENCH_DONE")
