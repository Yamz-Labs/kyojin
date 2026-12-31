"""Per-node time of the ERNIE layers on the core graph (EXL3 pack, linear=k1 or dequant), the SLOW-node ranking of the fast-path.
usage: ernie55_node_times.py <pack> <inputs.pt> <ref.pt> <out.json> [--device cuda] [--layers 0 1 2 ...] [--rows 1 N] [--reps 3] [--linear k1]
Inputs of layer L: inputs.pt[prompt][L] for 0/1, else ref.pt[(prompt, L-1)]['out'] (from ernie55_exl3_layers.py). Time of a node = time between two
hook calls with a device sync (so it includes the node's weight resolve on the first rep: the first rep is dropped). rows=1 is the decode cost per token
(empty state: the attention sees no history, so the attention number is a floor, not the 1M-context cost)."""
import argparse, json, os, sys, time, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.graph.builders import build
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.spec import Graph
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
from kyojin_core.backends.torch_ref import TorchRef

ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("inputs"); ap.add_argument("ref"); ap.add_argument("out")
ap.add_argument("--device", default="cuda"); ap.add_argument("--layers", type=int, nargs="*", default=[0, 1])
ap.add_argument("--rows", type=int, nargs="*", default=[1, 0]); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--linear", default="k1")
a = ap.parse_args()
cfg = json.load(open(os.path.join(a.pack, "config.json")))
inp, ref = torch.load(a.inputs), torch.load(a.ref, weights_only=False)
pn = sorted(inp)[0]
g = build(cfg)
W = HcHybridExl3Weights(a.pack, cfg=cfg, dtype="f32", device=a.device, linear=a.linear)
B = TorchRef()
sync = (lambda: torch.cuda.synchronize()) if a.device.startswith("cuda") else (lambda: None)
agg = collections.defaultdict(lambda: collections.defaultdict(list))     # (rows, layer, block) -> [ms per rep]
for L in a.layers:
    t = f"l{L}"
    nodes = [n for n in g.nodes if n.id.startswith(t + ".")]
    xin = "x0" if L == 0 else f"l{L-1}.out"
    sub = Graph(g.model_type, g.config, (xin, "pos"), (f"{t}.out",), nodes, {s: v for s, v in g.states.items() if s == f"kv{L}"})
    x0 = (inp[pn][L] if L in inp[pn] else ref[(pn, L - 1)]["out"]).to(a.device).float()
    for rows in a.rows:
        x = x0 if rows == 0 else x0[:rows]
        for rep in range(a.reps):
            cur = {"t": None, "tot": collections.defaultdict(float)}
            def hook(n, vals):
                sync(); now = time.perf_counter()
                if cur["t"] is not None:
                    cur["tot"][n.block] += (now - cur["t"]) * 1e3
                cur["t"] = time.perf_counter()
            ex = Executor(sub, B, W, lambda s, spec: {}, hook)
            sync(); cur["t"] = time.perf_counter()
            ex.run(**{xin: x, "pos": torch.arange(x.shape[0], device=a.device)})
            if rep > 0:
                for b, ms in cur["tot"].items():
                    agg[(x.shape[0], L, b)][rep].append(ms)
    print("layer", L, "done", flush=True)
rows = []
for (r, L, b), d in agg.items():
    v = sorted(sum(d.values(), []))
    rows.append({"rows": r, "layer": L, "block": b, "ms": v[len(v) // 2], "ms_per_tok": v[len(v) // 2] / r})
rows.sort(key=lambda z: (z["rows"], -z["ms"]))
json.dump(rows, open(a.out, "w"), indent=1)
for z in rows:
    print(f'rows={z["rows"]:<4} L{z["layer"]:<3} {z["block"]:<28} {z["ms"]:9.2f} ms  {z["ms_per_tok"]:9.3f} ms/tok')
if W.k1 is not None:
    from kyojin_core.backends import exl3_kernels as K
    print("k1 stats", K.stats(W.k1))
