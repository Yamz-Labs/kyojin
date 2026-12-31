"""ERNIE EXL3 pack, whole layers through the integrated backend (attn + fastops + exl3 mixins, K1 kernels) vs the CPU-dequant reference.
  --mode ref   TorchRef, linear=dequant, cpu (oracle), writes the stage tensors
  --mode fast  CudaBackend, linear=k1, cuda: per layer rel err vs --ref files, router picks, ms per layer at decode (1 row) and prefill (2048 rows)
usage: ernie55_integ_layers.py <pack> <inputs.pt> <feed.pt> <out.pt> --mode ref|fast --layers 0 1 .. [--src 13:10 ..] [--ref a.pt b.pt]
Input of layer L = feed[(prompt, S)]["out"] with S = --src for L, else L-1 (feed = a ref run: .pt with (prompt, layer) keys), or inputs.pt[prompt][L]."""
import argparse, json, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.graph.builders import build
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.spec import Graph
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights

ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("inputs"); ap.add_argument("feed"); ap.add_argument("out")
ap.add_argument("--mode", default="fast"); ap.add_argument("--layers", type=int, nargs="+", required=True)
ap.add_argument("--src", nargs="*", default=[]); ap.add_argument("--ref", nargs="*", default=[]); ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--dtype", default="f32"); ap.add_argument("--rows2k", type=int, default=2048)
a = ap.parse_args()
fast = a.mode == "fast"
dev = "cuda" if fast else "cpu"
src = {int(s.split(":")[0]): int(s.split(":")[1]) for s in a.src}
cfg = json.load(open(os.path.join(a.pack, "config.json")))
inp = torch.load(a.inputs)
feed = torch.load(a.feed, weights_only=False)
refs = [torch.load(p, weights_only=False) for p in a.ref]
tdt = {"f32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
g = build(cfg)
W = HcHybridExl3Weights(a.pack, cfg=cfg, dtype=a.dtype, device=dev, linear="k1" if fast else "dequant")
if fast:
    from kyojin_core.backends.cuda.backend import CudaBackend
    B = CudaBackend(dev)
else:
    from kyojin_core.backends.torch_ref import TorchRef
    B = TorchRef()
STAGES = {"nin_attn": "attn_in", "op": "attn_out", "s1": "x1", "nin_ffn": "ffn_in", "f": "ffn_out", "out": "out"}
res = {"meta": {"mode": a.mode, "dtype": a.dtype, "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(0) if fast else None}, "rows": []}


def sync():
    if fast: torch.cuda.synchronize()


def run(L, x, pos, capture):
    t = f"l{L}"
    nodes = [n for n in g.nodes if n.id.startswith(t + ".")]
    xin = "x0" if L == 0 else f"l{L-1}.out"
    sub = Graph(g.model_type, g.config, (xin, "pos"), (f"{t}.out",), nodes, {s: v for s, v in g.states.items() if s == f"kv{L}"})
    cap = {}
    def hook(n, vals):
        for o in n.outs:
            if o.startswith(t + ".") and o[len(t) + 1:] in list(STAGES) + ["sel"]:
                cap[o[len(t) + 1:]] = vals[o].detach().cpu()
    ex = Executor(sub, B, W, lambda s, spec: {}, hook if capture else (lambda n, v: None))
    sync(); t0 = time.perf_counter()
    ex.run(**{xin: x, "pos": pos})
    sync()
    return time.perf_counter() - t0, cap


def rel(x, y):
    x, y = x.double(), y.double()
    return float((x - y).norm() / y.norm().clamp_min(1e-30))


for pn, xs in inp.items():
    for L in a.layers:
        s = src.get(L, L - 1)
        x = (xs[L] if L in xs else feed[(pn, s)]["out"]).to(dev).to(tdt)
        pos = torch.arange(x.shape[0], device=dev)
        dt, cap = run(L, x, pos, True)
        res[(pn, L)] = {STAGES.get(k, k): (v if k == "sel" else v.double()) for k, v in cap.items()}
        row = {"layer": L, "prompt": pn, "input_from": "inputs" if L in xs else s, "first_s": round(dt, 3)}
        if fast:
            r = next((q[(pn, L)] for q in refs if (pn, L) in q), None)
            if r is not None:
                for k in ("out", "attn_out", "ffn_out"):
                    row[k + "_rel"] = rel(res[(pn, L)][k], r[k])
                if "sel" in r and "sel" in res[(pn, L)]:
                    a_, b_ = res[(pn, L)]["sel"].sort(-1)[0], r["sel"].sort(-1)[0]
                    row["router_same_rows"] = float((a_ == b_).all(-1).float().mean())
            x1, p1 = x[:1].contiguous(), pos[:1]
            xk = x.repeat(-(-a.rows2k // x.shape[0]), 1, 1)[:a.rows2k].contiguous()
            pk = torch.arange(xk.shape[0], device=dev)
            run(L, x1, p1, False)
            row["decode_ms"] = round(1e3 * statistics.median(run(L, x1, p1, False)[0] for _ in range(a.reps)), 2)
            run(L, xk, pk, False)
            row["prefill2k_ms"] = round(1e3 * statistics.median(run(L, xk, pk, False)[0] for _ in range(3)), 1)
            res["rows"].append(row)
        else:
            res["rows"].append(row)
        print(json.dumps(row), flush=True)
        if fast:
            W.cache.clear() if hasattr(W, "cache") and len(W.cache) > 4000 else None
if fast:
    from kyojin_core.backends import exl3_kernels as K
    res["stats"] = K.stats(W.k1); print("k1 stats", res["stats"], flush=True)
res["bound"] = dict(W.bound)
torch.save(res, a.out)
json.dump(res["rows"], open(a.out + ".json", "w"), indent=1)
print("done", len(res["rows"]), "layers", flush=True)
