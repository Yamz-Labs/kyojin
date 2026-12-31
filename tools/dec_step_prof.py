"""Kernels and GPU time of ONE served decode step (SessionPool.decode_batch, 1 user, the captured CUDA graph when the backend captures it), at a
given context. Same engine path as the server (BatchGraphEngine.from_pack: weight merges, graph capture); the context is filled by pool.prefill.
Prints: wall ms/step, replay-only GPU ms/step, kernels/step and per-kernel us/step (torch.profiler over --prof steps), optional JSON.
ROCm (torch.profiler returns no kernel there): --rocprof runs the tool again under the SDK's rocprofv3 and reads the kernel trace of the same --prof steps, with the
idle time between kernels; --seq prints one step in launch order.
usage: python tools/dec_step_prof.py PACK --ctx 8192 [--steps 32] [--prof 8] [--top 40] [--json out.json] [--stacks 'to|clone|cat']
--users N: N sessions of --ctx rows each, all decoded in every step; --ctx 4096,256: the sessions take these lengths in turn."""
import argparse, collections, json, os, random, sys, time
sys.path.insert(0, os.environ.get("BD_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--ctx", default="8192")
ap.add_argument("--steps", type=int, default=32)
ap.add_argument("--users", type=int, default=1)
ap.add_argument("--prof", type=int, default=8)
ap.add_argument("--top", type=int, default=40)
ap.add_argument("--json", default="")
ap.add_argument("--stacks", default="", help="torch function names (to|clone|cat|...): also run eager steps and print the code sites where they make new CUDA storage")
ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--rocprof", action="store_true")
ap.add_argument("--seq", action="store_true", help="--rocprof: one step, kernel by kernel: start us, length us, gap before it")
a = ap.parse_args()
ctxs = [int(x) for x in a.ctx.split(",")]


def rocprof():
    import csv, glob, shutil, statistics, subprocess, tempfile
    site = glob.glob(os.path.join(sys.prefix, "lib/python3*/site-packages/_rocm_sdk_devel/bin/rocprofv3"))
    d = tempfile.mkdtemp(prefix="decprof-", dir=os.environ.get("DEC_PROF_DIR") or os.path.expanduser("~"))
    try:
        r = subprocess.run([site[0] if site else "rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", d, "-o", "k", "--",
                            sys.executable, os.path.abspath(__file__), *[x for x in sys.argv[1:] if x not in ("--rocprof", "--seq")]], env={**os.environ, "DEC_STEP_TRACE": "1"})
        f = glob.glob(d + "/**/*kernel_trace.csv", recursive=True)
        if not f:
            raise SystemExit(f"no kernel trace (rc {r.returncode})")
        K = sorted((int(x["Start_Timestamp"]), int(x["End_Timestamp"]), x["Kernel_Name"]) for x in csv.DictReader(open(f[0])))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    cut = max(i for i in range(1, len(K)) if K[i][0] - K[i - 1][1] > 3e8)             # the steps come after the last 0.5 s pause
    K = K[cut:]
    n = len(K) // a.prof
    steps = [K[i * n:(i + 1) * n] for i in range(a.prof)]
    same = len(K) == n * a.prof and all([k[2] for k in s] == [k[2] for k in steps[0]] for s in steps)
    agg = collections.defaultdict(lambda: [0, 0.0])
    for b, e, name in K:
        agg[name][0] += 1
        agg[name][1] += (e - b) / 1e3
    span = [(s[-1][1] - s[0][0]) / 1e6 for s in steps]
    busy = sum(v[1] for v in agg.values()) / a.prof / 1e3
    print(f"DEC_STEP_ROCPROF ctx {a.ctx} kernels/step {len(K) / a.prof:.1f} same order {same} span {statistics.median(span):.3f} ms busy {busy:.3f} idle {statistics.median(span) - busy:.3f}")
    rows = sorted(agg.items(), key=lambda kv: -kv[1][1])
    for name, (c, t) in rows[:a.top]:
        print(f"{c / a.prof:7.1f} {t / a.prof:9.1f} us  {name[:120]}")
    if a.seq:
        s = steps[-1]
        for i, (b, e, name) in enumerate(s):
            print(f"SEQ {i:5d} {(b - s[0][0]) / 1e3:10.1f} {(e - b) / 1e3:8.1f} gap {(b - s[i - 1][1]) / 1e3 if i else 0:6.1f}  {name[:100]}")
    if a.json:
        json.dump({"ctx": a.ctx, "span_ms": statistics.median(span), "busy_ms": busy, "kernels": [{"name": k, "per_step": c / a.prof, "us_per_step": t / a.prof} for k, (c, t) in rows],
                   "seq": [[(b - steps[-1][0][0]) / 1e3, (e - b) / 1e3, k] for b, e, k in steps[-1]]}, open(a.json, "w"))


if a.rocprof:
    rocprof()
    raise SystemExit(0)
import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402
from kyojin_core.spec.state_iface import head_pick  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, max(ctxs) + a.steps * 4 + 512, slots=a.users)
pool = eng.pool
pool.close(eng.sid)
pool.max_sessions = a.users
sids = [pool.open() for _ in range(a.users)]
rng = random.Random(0)
words = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
nxt, t0 = {}, time.perf_counter()
for i, sid in enumerate(sids):
    ids, n = [], ctxs[i % len(ctxs)]
    while len(ids) < n:
        ids += pk.tokenizer.encode(" ".join(rng.choice(words) for _ in range(512)))
    ids = ids[:n]
    pool.prefill(sid, ids)
    nxt[sid] = ids[-1]
torch.cuda.synchronize()
print(f"prefill {a.users} x {a.ctx} rows {time.perf_counter() - t0:.1f}s", flush=True)

def step():
    global nxt
    with head_pick():                                               # a greedy round, as backends/lane_store_torch.decode runs it
        out = pool.decode_batch(nxt)
    nxt = {s: int(lg.argmax(-1).item()) for s, lg in out.items()}


for _ in range(6):
    step()
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(a.steps):
    step()
torch.cuda.synchronize()
wall = (time.perf_counter() - t) / a.steps * 1e3
rounds = [*(getattr(pool, "_bg", None) or {}).values(), *getattr(pool, "_ag", {}).values(), *(getattr(pool, "_gd1", None) or ())[1:]]
g = next((r.g for r in rounds if getattr(r, "g", None) is not None), None)
gpu = float("nan")
if g is not None:
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    g.replay(); torch.cuda.synchronize()
    e0.record()
    for _ in range(a.steps):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    gpu = e0.elapsed_time(e1) / a.steps
if os.environ.get("DEC_STEP_TRACE"):                                  # under rocprofv3 (--rocprof): the traced steps, alone after a pause
    print(f"wall {wall:.3f} ms/step  replay-gpu {gpu:.3f} ms/step graph {g is not None}", flush=True)
    time.sleep(0.5)
    for _ in range(a.prof):
        step()
    torch.cuda.synchronize()
    raise SystemExit(0)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(a.prof):
        step()
    torch.cuda.synchronize()
agg = collections.defaultdict(lambda: [0, 0.0])
for e in prof.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        k = agg[e.name]
        k[0] += 1
        k[1] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
n_k = sum(v[0] for v in agg.values()) / a.prof
us = sum(v[1] for v in agg.values()) / a.prof
print(f"DEC_STEP ctx {a.ctx} graph {g is not None} wall {wall:.3f} ms/step  replay-gpu {gpu:.3f} ms/step  kernels/step {n_k:.1f}  kernel-us/step {us:.0f}", flush=True)
rows = sorted(agg.items(), key=lambda kv: -kv[1][1])
for name, (c, tt) in rows[:a.top]:
    print(f"{c / a.prof:7.1f} {tt / a.prof:9.1f} us  {name[:120]}")
if a.json:
    json.dump({"ctx": a.ctx, "graph": g is not None, "wall_ms": wall, "replay_gpu_ms": gpu, "kernels_per_step": n_k, "kernel_us_per_step": us,
               "kernels": [{"name": n, "per_step": c / a.prof, "us_per_step": tt / a.prof} for n, (c, tt) in rows]}, open(a.json, "w"), indent=1)
if a.stacks:                                                          # where the copy / cast launches come from: eager steps of the same pool
    import traceback
    from torch.overrides import TorchFunctionMode
    for _ in range(2):
        step()
    torch.cuda.synchronize()
    names = set(a.stacks.split("|"))                                  # torch function names, e.g. to|clone|cat|contiguous|reshape|copy_|float
    sites = collections.Counter()

    def _ptrs(x, acc):
        if isinstance(x, torch.Tensor) and x.is_cuda:
            acc.add(x.untyped_storage().data_ptr())
        elif isinstance(x, (list, tuple)):
            for y in x:
                _ptrs(y, acc)
        return acc

    class _Sites(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = getattr(func, "__name__", str(func))
            if name in names and isinstance(out, torch.Tensor) and out.is_cuda and out.numel():
                if out.untyped_storage().data_ptr() not in _ptrs(list(args) + list((kwargs or {}).values()), set()):
                    fr = [f for f in traceback.extract_stack()[:-1] if "kyojin_core" in f.filename][-a.depth:]
                    where = " < ".join(f"{f.filename.split('kyojin_core/')[-1]}:{f.lineno}" for f in reversed(fr)) or "?"
                    src = args[0] if args and isinstance(args[0], torch.Tensor) else None
                    tag = f"{name} {str(src.dtype).replace('torch.', '') if src is not None else ''}->{str(out.dtype).replace('torch.', '')} {tuple(out.shape)}"
                    f = sys._getframe(1)
                    while f is not None and not hasattr(f.f_locals.get("n"), "block"):   # the graph node being run, when the caller is the executor
                        f = f.f_back
                    if f is not None:
                        tag += f" [{f.f_locals['n'].block}]"
                    sites[(tag, where)] += 1
            return out

    with _Sites():
        for _ in range(2):
            step()
    torch.cuda.synchronize()
    print(f"STACKS sites of new-storage {sorted(names)} per eager step: total {sum(sites.values()) / 2:.1f}", flush=True)
    for (tag, where), c in sites.most_common(a.top):
        print(f"{c / 2:7.1f}  {tag:60s} {where}")
