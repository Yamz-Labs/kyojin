"""Qwen3.8 27B EXL3 CUDA: GraphSpec (shared driver, state_iface kinds, n-gram drafter) vs plain greedy. Usage: PACK [N] [DEPTH] [OUT.json]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.spec.graph_spec import GraphSpec
from kyojin_core.spec.drafters import CopyDrafter
import kyojin_core.backends.cuda.blocks_exl3_gdn_kda  # noqa: F401 (registers the state kinds)
import adapters

CODE = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
PROMPTS = ["Repeat this code exactly, then add a docstring to each function:\n" + CODE + "\n" + CODE.replace("fib", "fib2"),
           "Write a Python class Stack with push, pop, peek and is_empty, with docstrings and a short usage example.",
           "List the days of the week, then the months of the year, then repeat the days of the week in French.",
           "Explain what a hash table is in two sentences.", "What is 17 times 23? Show the steps.", "Summarise the plot of Romeo and Juliet."]
pack, N, D = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 128, int(sys.argv[3]) if len(sys.argv) > 3 else 3
M = adapters.load("qwen38", pack, "cuda"); dev = "cuda"


def plain(ids, n):
    ex = Executor(M.graph, M.backend, M.weights, M.new_state)
    run = lambda t, p0: ex.run(tokens=torch.as_tensor(t, dtype=torch.long, device=dev), pos=torch.arange(p0, p0 + len(t), device=dev), head_rows="last")["logits"]
    lg, out = run(ids, 0), []
    for i in range(n):
        nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax()); out.append(nx)
        if nx in M.eos: break
        lg = run([nx], len(ids) + i)
    return out


res = {"plain": [], "spec": []}; tp = ts = 0.0; ntok = 0
for q in PROMPTS:
    ids = M.chat_ids([{"role": "user", "content": q}], False)
    torch.cuda.synchronize(); t0 = time.time(); a = plain(ids, N); torch.cuda.synchronize(); tp += time.time() - t0
    gs = GraphSpec(Executor(M.graph, M.backend, M.weights, M.new_state), CopyDrafter(), [], depth=D)
    t0 = time.time(); b = gs.generate(ids, N, stop=set(M.eos)); torch.cuda.synchronize(); ts += time.time() - t0
    ntok += len(a); res["plain"].append(a); res["spec"].append(b)
    print(len(a), len(b), "same" if a == b else "DIFF@%d" % next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))), "acc/drafted", gs.acc, gs.drafted, flush=True)
same = [a == b for a, b in zip(res["plain"], res["spec"])]
print("RESULT identical", sum(same), "/", len(same), "plain tok/s %.1f spec tok/s %.1f speedup %.2fx" % (ntok / tp, ntok / ts, tp / ts), flush=True)
if len(sys.argv) > 4: json.dump({"same": same, "speedup": tp / ts, "plain_tps": ntok / tp, "spec_tps": ntok / ts, **res}, open(sys.argv[4], "w"))
