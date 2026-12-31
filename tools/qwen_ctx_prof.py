"""Qwen3.8 EXL3 CUDA: where the decode step time goes as the context grows. For each context: chunked prefill, whole-step-graph decode ms/step,
then torch-profiler kernel tables (GPU ms per step, per kernel name) of eager steps with T = 1 row (plain decode) and T = R rows (spec verify shape).
Kernels whose time grows with the context are the long-context levers. Usage: PACK CTXS(comma list) [R=4] [OUT.json]"""
import json, os, sys, time
import torch
from torch.profiler import profile, ProfilerActivity
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.backends.cuda.graph_decode import GraphDecode
import adapters

pack, CTXS = sys.argv[1], [int(x) for x in sys.argv[2].split(",")]
R = int(sys.argv[3]) if len(sys.argv) > 3 else 4
M = adapters.load("qwen38", pack, "cuda"); dev = "cuda"; out = {"env": {k: v for k, v in os.environ.items() if k.startswith(("KYOJIN_", "EXL3_"))}}
base = M.chat_ids([{"role": "user", "content": "Summarise the following text. " + "The quick brown fox jumps over the lazy dog near the river bank. " * 4000}], False)


def ktable(fn, steps):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
    rows = {}
    for e in prof.key_averages():
        if e.device_type == torch.autograd.DeviceType.CUDA and e.device_time_total > 0:
            k = e.key[:90]
            rows[k] = rows.get(k, [0.0, 0])
            rows[k][0] += e.device_time_total / steps / 1e3; rows[k][1] += e.count / steps
    return dict(sorted(((k, [round(v[0], 4), v[1]]) for k, v in rows.items()), key=lambda kv: -kv[1][0]))


def run_ctx(ctx, quick=False):
    ids = (base * (ctx // len(base) + 1))[:ctx]
    ex = Executor(M.graph, M.backend, M.weights, M.new_state)
    run = lambda t, p0: ex.run(tokens=torch.as_tensor(t, dtype=torch.long, device=dev), pos=torch.arange(p0, p0 + len(t), device=dev), head_rows="last")["logits"]
    torch.cuda.empty_cache(); lg = None
    for a in range(0, ctx, 1024):
        lg = run(ids[a:a + 1024], a)
    nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
    res = {}
    gd = GraphDecode(ex); n = 6 if quick else 24; p = ctx
    for i in range(n):
        if i == 4:
            torch.cuda.synchronize(); t0 = time.time()
        lg = gd.step(nx, p); p += 1; nx = int(lg.reshape(-1, lg.shape[-1])[-1].argmax())
    torch.cuda.synchronize(); res["graph_ms"] = round((time.time() - t0) / (n - 4) * 1e3, 3)
    del gd
    if quick:
        return res
    st = {"p": p, "nx": nx}

    def one():
        lg_ = run([st["nx"]], st["p"]); st["p"] += 1; st["nx"] = int(lg_.reshape(-1, lg_.shape[-1])[-1].argmax())

    def rows():
        run([st["nx"]] * R, st["p"]); st["p"] += R

    for f in (one, rows):
        f(); f()                                      # warm (Triton compile for this shape)
    res["T1"] = ktable(one, 3)
    res[f"T{R}"] = ktable(rows, 3)
    res["T1_gpu_ms"] = round(sum(v[0] for v in res["T1"].values()), 3); res[f"T{R}_gpu_ms"] = round(sum(v[0] for v in res[f"T{R}"].values()), 3)
    return res


run_ctx(600, True)                                    # warm: triton compile, graph machinery
for ctx in CTXS:
    try:
        out[ctx] = run_ctx(ctx)
    except torch.cuda.OutOfMemoryError:
        out[ctx] = {"oom": True}
    r = out[ctx]
    print("CTX", ctx, {k: v for k, v in r.items() if not k.startswith("T") or k.endswith("_ms")}, flush=True)
    for t in ("T1", f"T{R}"):
        for k, v in list(r.get(t, {}).items())[:14]:
            print(f"  {t} {v[0]:8.3f} ms x{v[1]:<6} {k}", flush=True)
    torch.cuda.empty_cache()
    if len(sys.argv) > 4:
        json.dump(out, open(sys.argv[4], "w"), indent=1)
