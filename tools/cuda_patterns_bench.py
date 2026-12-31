"""Decode-step timing on the reduced real-shape Inkling graph (synthetic weights): compiled Program (CUDA patterns) vs the plain node list, same backend, T=1 steps.
The full-model number (served step vs core step) needs the whole 2304-wide model resident: see W4_cuda_patterns.md."""
import json, sys, time
sys.path.insert(0, ".")
import torch
from tests.backends import test_cuda_patterns as T
from kyojin_core.backends.torch_ref import new_state
from kyojin_core.graph.program import ProgramExecutor, compile_program

g = T.small_graph(); W = T.make_weights(g, "cuda"); be = T.StubMoe("cuda")
arms = {"patterns": compile_program(g, be.fused_patterns()), "per_node": compile_program(g, [])}
res = {"nodes": len(g.nodes), "steps_patterns": len(arms["patterns"].steps)}
for name, prog in arms.items():
    ex = ProgramExecutor(prog, be, W.get, new_state=new_state)
    torch.manual_seed(1)
    ex.run(emb=torch.randn(5, T.D, device="cuda"), pos=torch.arange(5, device="cuda"))
    pos, ts = 5, []
    for i in range(40):
        x = torch.randn(1, T.D, device="cuda"); p = torch.tensor([pos], device="cuda"); pos += 1
        torch.cuda.synchronize(); t0 = time.perf_counter(); ex.run(emb=x, pos=p); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
    ts = sorted(ts[5:]); res[name + "_ms_median"] = round(ts[len(ts) // 2], 2); res[name + "_ms_p10_p90"] = [round(ts[len(ts) // 10], 2), round(ts[-len(ts) // 10], 2)]
print("BENCH", json.dumps(res))
