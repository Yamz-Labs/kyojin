"""Qwen3.8 27B EXL3 CUDA: where the extra cost of an M-row verify step goes. Times every distinct exl3 linear of the graph (one per weight name, all layers) at
M = 1 .. 5 rows (each linear in its own CUDA graph of 20 calls, so launch overhead is out) and prints the summed per-step linear time per M next to the
measured whole-step replay of GraphSpec.warmup. Usage: PACK [OUT.json]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.spec.graph_spec import GraphSpec
from kyojin_core.spec.drafters import CopyDrafter
import adapters

M = adapters.load("qwen38", sys.argv[1], "cuda")
ex = Executor(M.graph, M.backend, M.weights, M.new_state)
gs = GraphSpec(ex, CopyDrafter(), [], depth=4, graph=True)
warm = M.chat_ids([{"role": "user", "content": "Hello there, how are you today?"}], False)
step = {r: 1000 * c for r, c in gs.warmup(warm).items()}
print("STEP ms", step, flush=True)
be = M.backend
names = []
for n in M.graph.nodes:
    for role, w in n.weights.items():
        t = M.weights(w)
        if t is not None and getattr(t, "fmt", None) == "exl3":
            names.append((n.block, role, w, t))
lin = {}
for blk, role, w, t in names:
    k = (blk, role)
    L = be.L(t)
    tot = {}
    for rows in range(1, 6):
        x = torch.randn(rows, L.in_features, device="cuda", dtype=torch.half)
        for _ in range(3):
            L(x)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(20):
                L(x)
        g.replay(); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        tot[rows] = (time.time() - t0) / 60 * 1000
    a = lin.setdefault(k, {r: 0.0 for r in range(1, 6)})
    for r in tot:
        a[r] += tot[r]
    lin.setdefault("_n", {}).setdefault(str(k), 0)
    lin["_n"][str(k)] += 1
summ = {r: sum(v[r] for k, v in lin.items() if k != "_n") for r in range(1, 6)}
print("LINEAR ms per step by M", {r: round(v, 2) for r, v in summ.items()}, flush=True)
for k, v in lin.items():
    if k != "_n":
        print("  ", k, lin["_n"][str(k)], {r: round(x, 3) for r, x in v.items()}, flush=True)
if len(sys.argv) > 2:
    json.dump({"step_ms": step, "linear_ms": summ, "by_kind": {str(k): v for k, v in lin.items() if k != "_n"}}, open(sys.argv[2], "w"))
