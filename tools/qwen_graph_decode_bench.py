"""Qwen3.8 27B CUDA: plain decode eager vs whole-step CUDA graph on the common backend (static KV). Greedy ids must match. Usage: PACK [N] [OUT.json]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.backends.cuda.graph_decode import GraphDecode
import adapters
pack, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128; M = adapters.load("qwen38", pack, "cuda"); dev = "cuda"
PROMPTS = ["Explain what a hash table is in two sentences.", "Write a Python function that reverses a linked list.", "What is 17 times 23? Show the steps."]
res = {}
for arm in ("eager", "graph"):
    outs, tt = [], 0.0
    for q in PROMPTS:
        ids = M.chat_ids([{"role": "user", "content": q}], False)
        ex = Executor(M.graph, M.backend, M.weights, M.new_state)
        lg = ex.run(tokens=torch.as_tensor(ids, dtype=torch.long, device=dev), pos=torch.arange(len(ids), device=dev), head_rows="last")["logits"]
        nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax()); out = [nx]; gd = GraphDecode(ex) if arm == "graph" else None
        torch.cuda.synchronize(); t0 = time.time()
        for i in range(N - 1):
            if nx in M.eos: break
            p = len(ids) + i
            if gd: lg = gd.step(nx, p)
            else: lg = ex.run(tokens=torch.tensor([nx], device=dev), pos=torch.tensor([p], device=dev), head_rows="last")["logits"]
            nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax()); out.append(nx)
        torch.cuda.synchronize(); tt += time.time() - t0; outs.append(out)
        if gd: print('graph counts eager/capture/replay', gd.n_eager, gd.n_capture, gd.n_replay, 'caps', gd._caps()[:2], flush=True)
    res[arm] = {"tps": sum(len(o) for o in outs) / tt, "ids": outs}; print(arm, "tok/s %.1f" % res[arm]["tps"], flush=True)
same = [a == b for a, b in zip(res["eager"]["ids"], res["graph"]["ids"])]
print("RESULT identical", sum(same), "/", len(same), "eager %.1f graph %.1f tok/s speedup %.2fx" % (res["eager"]["tps"], res["graph"]["tps"], res["graph"]["tps"] / res["eager"]["tps"]), flush=True)
if len(sys.argv) > 3: json.dump({"same": same, **res}, open(sys.argv[3], "w"))
