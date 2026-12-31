"""One load, one warm + one profiled prefill chunk of T rows (ROCm/CUDA torch.profiler): top device kernels by total time, and the sum per GEMM family.
usage: python tools/strix_pf_prof.py PACK [--T 2048] [--n 2] [--top 25]"""
import argparse, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser(); ap.add_argument("pack"); ap.add_argument("--T", type=int, default=2048); ap.add_argument("--ctx", type=int, default=16384)
ap.add_argument("--top", type=int, default=25); ap.add_argument("--n", type=int, default=2)
a = ap.parse_args()
import time, torch
from torch.profiler import profile, ProfilerActivity
from kyojin_core.server.batch_engine import BatchGraphEngine
from kyojin_core.server.graph_engine import load_pack
pk = load_pack(a.pack, "cuda", None); eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1); pool = eng.pool; pool.close(eng.sid)
rng = random.Random(0); W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
ids = pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(4 * a.T)))[:a.T]; pool.chunk = max(pool.chunk, a.T)


def run():
    sid = pool.open(); torch.cuda.synchronize(); t = time.perf_counter(); pool.prefill(sid, ids); torch.cuda.synchronize(); pool.close(sid); return time.perf_counter() - t


run(); w = min(run() for _ in range(a.n)); print(f"WALL T={a.T}: {w * 1e3:.0f} ms = {a.T / w:.0f} tok/s", flush=True)
with profile(activities=[ProfilerActivity.CUDA]) as p:
    run()
ev = [e for e in p.key_averages() if e.device_time_total > 0]
tot = sum(e.device_time_total for e in ev)
print(f"device total {tot / 1e3:.0f} ms")
for e in sorted(ev, key=lambda e: -e.device_time_total)[:a.top]:
    print(f"{e.device_time_total / 1e3:8.1f} ms {100 * e.device_time_total / tot:5.1f}% n={e.count:5d} {e.key[:110]}")
