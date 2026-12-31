"""Qwen3.8 27B EXL3 CUDA: prefill tok/s + whole-step-graph decode tok/s + peak VRAM at the given contexts (no ladder). Usage: PACK CTXS(comma list) [OUT.json]"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.backends.cuda.graph_decode import GraphDecode
import adapters
pack, CTXS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]; M = adapters.load("qwen38", pack, "cuda"); dev = "cuda"; out = {}
base = M.chat_ids([{"role": "user", "content": "Summarise the following text. " + "The quick brown fox jumps over the lazy dog near the river bank. " * 4000}], False)
def run_ctx(ctx, quick=False):
    ids = (base * (ctx // len(base) + 1))[:ctx]
    ex = Executor(M.graph, M.backend, M.weights, M.new_state)
    run = lambda t, p0: ex.run(tokens=torch.as_tensor(t, dtype=torch.long, device=dev), pos=torch.arange(p0, p0 + len(t), device=dev), head_rows="last")["logits"]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time(); lg = None
    for a in range(0, ctx, 1024): lg = run(ids[a:a + 1024], a)
    torch.cuda.synchronize(); tp = time.time() - t0
    nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax()); gd = GraphDecode(ex); n = 8 if quick else 36
    for i in range(n):
        if i == 4: torch.cuda.synchronize(); t0 = time.time()
        lg = gd.step(nx, ctx + i); nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
    torch.cuda.synchronize(); td = time.time() - t0
    return {"prefill_tps": ctx / tp, "decode_tps": (n - 4) / td, "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
run_ctx(600, True)                                  # warm: triton compile, graph machinery
for ctx in CTXS:
    try: out[ctx] = run_ctx(ctx)
    except torch.cuda.OutOfMemoryError: out[ctx] = {"oom": True}
    print("CTX", ctx, out[ctx], flush=True); torch.cuda.empty_cache()
if len(sys.argv) > 3: json.dump(out, open(sys.argv[3], "w"))
