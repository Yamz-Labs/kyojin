"""Per-step host overhead of the graphed 1-user decode (no profiler): wall of pool.decode_batch + argmax, the pure GPU time of the captured
step (g.replay() alone, back to back), and the CPU time of the step's host prelude (decode_batch entry -> replay call).
usage: python tools/step_overhead.py PACK [--steps 32] [--ctx 4096]"""
import argparse, os, sys, time
sys.path.insert(0, os.environ.get("BD_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--ctx", type=int, default=4096)
a = ap.parse_args()
import torch  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402
from kyojin_core.backends.cuda import graph_decode as GD  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool
pool.close(eng.sid)
pool.max_sessions = 1
sid = pool.open()
ids = pk.tokenizer.encode("river stone garden light paper window market silver forest engine morning winter " * 4)[:40]
pool.prefill(sid, ids)
nxt = {sid: ids[-1]}
T_PRE = []
orig = torch.cuda.CUDAGraph.replay
t_entry = [0.0]


def replay(self):
    T_PRE.append(time.perf_counter() - t_entry[0])
    return orig(self)


def step():
    global nxt
    t_entry[0] = time.perf_counter()
    out = pool.decode_batch(nxt)
    nxt = {s: int(lg.argmax(-1).item()) for s, lg in out.items()}


for _ in range(6):
    step()
torch.cuda.synchronize()
torch.cuda.CUDAGraph.replay = replay
t = time.perf_counter()
for _ in range(a.steps):
    step()
torch.cuda.synchronize()
wall = (time.perf_counter() - t) / a.steps * 1e3
torch.cuda.CUDAGraph.replay = orig
g = next((bg.g for bg in (getattr(pool, "_bg", None) or {}).values() if getattr(bg, "g", None) is not None), None)
gpu = float("nan")
if g is not None:
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    g.replay(); torch.cuda.synchronize()
    e0.record()
    for _ in range(a.steps):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    gpu = e0.elapsed_time(e1) / a.steps
pre = sorted(T_PRE)[len(T_PRE) // 2] * 1e3 if T_PRE else float("nan")
print("STEP_OVERHEAD wall %.3f ms  gpu(replay only) %.3f ms  host prelude (median, entry->replay) %.3f ms  rest %.3f ms  replays %d" % (
    wall, gpu, pre, wall - gpu - pre, len(T_PRE)), flush=True)
