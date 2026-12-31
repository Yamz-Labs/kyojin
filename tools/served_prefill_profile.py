"""Where the SERVED single-request prefill goes (GraphSpec.prefill over the session decoder: model chunk forwards + the spec head's
per-chunk prefill_chunk, e.g. Qwen MTP), one load, through gs.generate(ids, 1) = the served request path (KV reserve, arm_states, prefill, one token). Times each part with CUDA syncs and prints the top kernels of the whole prompt.
Unlike tools/prefill_profile.py (SessionPool.prefill path, no spec head) this is the path a single greedy HTTP request takes.
Usage: PACK [--T 10000] [--ctx 33280] [--rows 30] [--reps 2]"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--T", type=int, default=10000)
ap.add_argument("--ctx", type=int, default=33280)
ap.add_argument("--rows", type=int, default=30)
ap.add_argument("--reps", type=int, default=2)
ap.add_argument("--where", default="", help="kernel-name substring ('all': every kernel): also print the launching cpu op (name + input dims) of each matching kernel (chrome trace, external id)")
a = ap.parse_args()

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
print("profile env:", pk.profile_env, flush=True)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool, sid = eng.pool, eng.sid
gs = pool.decoder(sid)
print("decoder:", type(gs).__name__, "head:", type(getattr(gs, "dr", None)).__name__, "chunk:", gs._prefill_chunk(a.T) if hasattr(gs, "_prefill_chunk") else "?", flush=True)

T = {"run": 0.0, "head": 0.0}
N = {"run": 0, "head": 0}


def timed(key, fn):
    def w(*x, **k):
        torch.cuda.synchronize()
        t = time.time()
        r = fn(*x, **k)
        torch.cuda.synchronize()
        T[key] += time.time() - t
        N[key] += 1
        return r
    return w


gs.ex.run = timed("run", gs.ex.run)
if getattr(gs, "dr", None) is not None and hasattr(gs.dr, "prefill_chunk"):
    gs.dr.prefill_chunk = timed("head", gs.dr.prefill_chunk)

WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()


def ids_for(seed):
    rng = random.Random(seed)
    return pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(4 * a.T)))[:a.T]


def one(seed, prof=None):
    for k in T:
        T[k], N[k] = 0.0, 0
    ids = ids_for(seed)
    torch.cuda.synchronize()
    t = time.time()
    if prof is None:
        gs.generate(ids, 1)
    else:
        with prof:
            gs.generate(ids, 1)
    torch.cuda.synchronize()
    dt = time.time() - t
    print(f"seed {seed}: {len(ids)} rows {dt:.3f} s = {len(ids) / dt:.0f} tok/s | model run {T['run']:.3f} s x{N['run']} | head prefill_chunk {T['head']:.3f} s x{N['head']} | rest {dt - T['run'] - T['head']:.3f} s", flush=True)
    return dt


for r in range(a.reps):
    one(100 + r)
prof = profile(activities=[ProfilerActivity.CUDA] + ([ProfilerActivity.CPU] if a.where else []), record_shapes=bool(a.where))
one(999, prof)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=a.rows, max_name_column_width=90))

if a.where:
    import collections, json, tempfile
    tf = tempfile.mktemp(suffix=".json")
    prof.export_chrome_trace(tf)
    ev = json.load(open(tf))["traceEvents"]
    os.unlink(tf)
    cpu = {}
    for e in ev:
        if e.get("cat") == "cpu_op":
            cpu.setdefault(e["args"].get("External id"), []).append(e)
    agg = collections.defaultdict(lambda: [0, 0.0])
    for e in ev:
        if e.get("cat") == "kernel" and (a.where == "all" or a.where in e.get("name", "")):
            c = cpu.get(e["args"].get("External id")) or [{"name": "?", "args": {}}]
            c = c[0]
            k = (c["name"], str(c["args"].get("Input Dims"))[:160], e["name"][:90])
            agg[k][0] += 1
            agg[k][1] += e["dur"] / 1000
    for k, (n, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:max(12, a.rows)]:
        print(f"WHERE {ms:9.1f} ms x{n:3d} {k}")
