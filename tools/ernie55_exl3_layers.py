"""ERNIE EXL3 pack, one layer at a time through the core graph (ernie5_5_moe builder, torch_ref blocks).
usage: ernie55_exl3_layers.py <pack dir> <inputs.pt {prompt: {layer: x [T,4,4096]}}> <out.pt> [--device cpu|cuda] [--dtype f32|bf16] [--layers 0 1]"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.graph.builders import build
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.spec import Graph
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
from kyojin_core.backends.torch_ref import TorchRef

ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("inputs"); ap.add_argument("out")
ap.add_argument("--feed", default=None, help="a ref result .pt: layer L without an input takes feed[(prompt, L-1)]['out']"); ap.add_argument("--linear", default="dequant", help="dequant | k1 (EXL3 trellis kernels)"); ap.add_argument("--device", default="cpu"); ap.add_argument("--dtype", default="f32"); ap.add_argument("--layers", type=int, nargs="*", default=[0, 1])
a = ap.parse_args()
cfg = json.load(open(os.path.join(a.pack, "config.json")))
inp = torch.load(a.inputs)
feed = torch.load(a.feed, weights_only=False) if a.feed else None
tdt = {"f32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
g = build(cfg)
W = HcHybridExl3Weights(a.pack, cfg=cfg, dtype=a.dtype, device=a.device, linear=a.linear)
B = TorchRef()
STAGES = {"nin_attn": "attn_in", "op": "attn_out", "s1": "x1", "nin_ffn": "ffn_in", "f": "ffn_out", "out": "out"}
res = {"meta": {"device": a.device, "dtype": a.dtype, "torch": str(torch.__version__), "hip": getattr(torch.version, "hip", None)}, "slow": {}}
for pn, xs in inp.items():
    for L in a.layers:
        t = f"l{L}"
        nodes = [n for n in g.nodes if n.id.startswith(t + ".")]
        xin = "x0" if L == 0 else f"l{L-1}.out"
        sub = Graph(g.model_type, g.config, (xin, "pos"), (f"{t}.out",), nodes, {s: v for s, v in g.states.items() if s == f"kv{L}"})
        cap = {}
        def hook(n, vals):
            for o in n.outs:
                if o.startswith(t + ".") and o[len(t) + 1:] in list(STAGES) + ["sel"]:
                    cap[o[len(t) + 1:]] = vals[o].detach().cpu()
        ex = Executor(sub, B, W, lambda s, spec: {}, hook)
        x = (xs[L] if L in xs else (feed or res)[(pn, L - 1)]["out"]).to(a.device).to(tdt)
        pos = torch.arange(x.shape[0], device=a.device)
        if a.device.startswith("cuda"): torch.cuda.synchronize()
        t0 = time.time()
        ex.run(**{xin: x, "pos": pos})
        if a.device.startswith("cuda"): torch.cuda.synchronize()
        res[("time", pn, L)] = time.time() - t0
        res[(pn, L)] = {STAGES.get(k, k): v.double() for k, v in cap.items()}
        print(pn, "layer", L, f"{time.time()-t0:.1f}s", flush=True)
res["bound"] = dict(W.bound)
if W.k1 is not None:
    from kyojin_core.backends import exl3_kernels as K
    res["stats"] = K.stats(W.k1); print("k1 stats", res["stats"], flush=True)
torch.save(res, a.out)
print("bound", len(W.bound), "linears;", sum(v == "exl3-dequant" for v in W.bound.values()), "dequant", flush=True)
