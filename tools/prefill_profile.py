"""Where a prefill chunk's GPU time goes, with the Python callers: ONE load (BatchGraphEngine.from_pack), a warm prefill, then one --T prefill under
torch.profiler (record_shapes + with_stack). Prints the top GPU kernels, the top aten ops by (input shape) and the top aten ops by caller stack.
Usage: python tools/prefill_profile.py PACK [--T 2048] [--rows 25] [--stack 6]"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--rows", type=int, default=25)
ap.add_argument("--stack", type=int, default=6)
ap.add_argument("--ctx", type=int, default=16384)
ap.add_argument("--before", type=int, default=0, help="prefill this many tokens first (not profiled), then profile the next T in the same session")
ap.add_argument("--cprofile", action="store_true", help="instead of the GPU profiler: cProfile (python host time) of the --T chunk, top by tottime and cumtime")
ap.add_argument("--gaps", action="store_true", help="print the GPU idle gaps (host stalls) of the profiled chunk, attributed to the kernel that waited")
ap.add_argument("--light", action="store_true", help="CUDA activity only (no CPU ops / shapes / stacks): kernel table, low overhead")
a = ap.parse_args()

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool
if os.environ.get("PP_CHUNK"):  # PP_CHUNK=n: prefill chunk size (pool.chunk) for every pass
    pool.chunk = int(os.environ["PP_CHUNK"])
pool.close(eng.sid)
rng = random.Random(0)
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
ids = pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(4 * (a.T + a.before))))[:a.T + a.before]
if os.environ.get("PP_RAND"):  # PP_RAND=1: warm-ups keep the word prompt, the profiled pass gets fresh random ids (cold n-gram / expert rows like a new served prompt)
    _w = ids
    ids = [rng.randrange(1000, 100000) for _ in range(a.T + a.before)]


def prefill(n, before=0, prof=None):
    sid = pool.open()
    try:
        if before:
            pool.prefill(sid, ids[:before])
        torch.cuda.synchronize()
        t = time.time()
        if prof is None:
            pool.prefill(sid, ids[before:before + n])
        else:
            with prof:
                pool.prefill(sid, ids[before:before + n])
        torch.cuda.synchronize()
        return time.time() - t
    finally:
        pool.close(sid)


print(f"warm {prefill(512):.2f} s" + ("" if a.T + a.before > 4096 else f", T={a.T} {prefill(a.T):.2f} s"), flush=True)
if os.environ.get("PF_REPEAT"):
    from kyojin_core.weights import rowtable as _rt
    _s0 = dict(_rt.STATS)
    print(f"repeat run1 {prefill(a.T, a.before):.2f} s rowtable STATS {dict(_rt.STATS)} BEFORE {_s0}", flush=True)
if a.cprofile:
    import cProfile, pstats
    cp = cProfile.Profile()
    class _P:
        def __enter__(self): cp.enable()
        def __exit__(self, *e): cp.disable()
    dt = prefill(a.T, a.before, _P())
    print(f"cprofile T={a.T} after {a.before}: {dt:.2f} s", flush=True)
    if os.environ.get("PF_REPEAT"):
        print(f"rowtable STATS after {dict(_rt.STATS)}", flush=True)
    for key in ("tottime", "cumtime"):
        pstats.Stats(cp).sort_stats(key).print_stats(22)
    pstats.Stats(cp).print_callers("take|bincount")
    sys.exit(0)
prof = profile(activities=[ProfilerActivity.CUDA] if a.light else [ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=not a.light, with_stack=not a.light)
dt = prefill(a.T, a.before, prof)
print(f"profiled T={a.T} after {a.before}: {dt:.2f} s ({a.T / dt:.1f} tok/s)", flush=True)
if a.gaps:
    from collections import defaultdict
    from torch.autograd import DeviceType
    ev = sorted((e for e in prof.events() if e.device_type == DeviceType.CUDA), key=lambda e: e.time_range.start)
    agg, big, end, tot = defaultdict(lambda: [0.0, 0]), [], None, 0.0
    for e in ev:
        if end is not None and e.time_range.start > end:
            g = e.time_range.start - end; tot += g; agg[e.name[:60]][0] += g; agg[e.name[:60]][1] += 1; big.append((g, e.name[:60]))
        end = max(end or 0, e.time_range.end)
    print(f"GAPS total {tot / 1e3:.0f} ms over {len(ev)} kernels; span {(end - ev[0].time_range.start) / 1e3:.0f} ms", flush=True)
    for n, (g, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:15]:
        print(f"  gap before {n:60s} {g / 1e3:8.1f} ms in {c:4d} gaps", flush=True)
    for g, n in sorted(big, reverse=True)[:8]:
        print(f"  biggest {g / 1e3:8.1f} ms before {n}", flush=True)
ka = prof.key_averages()
print(ka.table(sort_by="self_cuda_time_total", row_limit=a.rows, max_name_column_width=90), flush=True)
if a.light:
    sys.exit(0)
print(prof.key_averages(group_by_input_shape=True).table(sort_by="cuda_time_total", row_limit=a.rows, max_name_column_width=40, max_shapes_column_width=110), flush=True)
print(prof.key_averages(group_by_stack_n=a.stack).table(sort_by="cuda_time_total", row_limit=a.rows, max_name_column_width=40, max_src_column_width=150), flush=True)
print("== GPU time by kyojin_core caller (top-level aten op, input shapes, innermost kyojin_core frames)", flush=True)
from collections import defaultdict  # noqa: E402


agg = defaultdict(lambda: [0.0, 0])
for e in prof.events():
    if not e.kernels:
        continue
    op = e
    while op.cpu_parent is not None and op.cpu_parent.name.startswith("aten::"):
        op = op.cpu_parent
    fr, q = [], op.cpu_parent
    while q is not None and len(fr) < 3:
        if "kyojin_core/" in q.name:
            fr.append(q.name.split("kyojin_core/")[-1])
        q = q.cpu_parent
    kn = e.kernels[0].name if not op.name.startswith("aten::") else op.name
    k = (kn[:40], str(op.input_shapes)[:80] if op.name.startswith("aten::") else "", " < ".join(fr))
    agg[k][0] += sum(getattr(x, "duration", 0) for x in e.kernels)
    agg[k][1] += 1
for (name, sh, fr), (t, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:a.rows]:
    print(f"{t / 1e3:9.1f} ms {c:6d}x {name:40s} {sh:80s} {fr}", flush=True)
