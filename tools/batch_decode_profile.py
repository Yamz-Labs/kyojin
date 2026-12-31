"""Where a batched decode step (SessionPool.decode_batch, N sessions) spends its GPU time, with the per-step wall.
Usage: python tools/batch_decode_profile.py PACK [--users 4] [--steps 8] [--rows 25]"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--users", type=int, default=4)
ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--rows", type=int, default=25)
ap.add_argument("--ctx", type=int, default=4096)
a = ap.parse_args()

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool
pool.close(eng.sid)
pool.max_sessions = a.users
rng = random.Random(0)
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
sids, nxt = [], {}
for u in range(a.users):
    ids = pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(64)))[:48]
    sid = pool.open()
    pool.prefill(sid, ids)
    sids.append(sid)
    nxt[sid] = ids[-1]


def steps(n):
    global nxt
    for _ in range(n):
        out = pool.decode_batch(nxt)
        nxt = {s: int(lg.argmax(-1).item()) for s, lg in out.items()}


steps(5)
torch.cuda.synchronize()
t = time.time()
steps(a.steps)
torch.cuda.synchronize()
dt = (time.time() - t) / a.steps
print(f"users={a.users} step {dt * 1000:.1f} ms  ({a.users / dt:.1f} tok/s aggregate, {1 / dt:.1f} per user)", flush=True)
prof = profile(activities=[ProfilerActivity.CUDA])
with prof:
    steps(3)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=a.rows, max_name_column_width=70), flush=True)

if os.environ.get("BD_SEQ"):                      # one step's kernels in issue order (us), to find adjacent glue chains to fuse
    p1 = profile(activities=[ProfilerActivity.CUDA])
    with p1:
        steps(1)
        torch.cuda.synchronize()
    ev = sorted((e for e in p1.events() if e.device_type.name == "CUDA"), key=lambda e: e.time_range.start)
    print("SEQ %d kernels" % len(ev))
    t_end = None
    for e in ev:
        gap = 0.0 if t_end is None else e.time_range.start - t_end
        print("SEQ %8.2f %6.2f %s" % (e.time_range.elapsed_us(), gap, e.name[:110]))
        t_end = e.time_range.end

if os.environ.get("BD_SRCOPS"):                  # eager step: which Python lines issue the copy / elementwise aten ops
    import collections, re as _re, traceback
    from torch.utils._python_dispatch import TorchDispatchMode
    pat = _re.compile(os.environ["BD_SRCOPS"] if os.environ["BD_SRCOPS"] not in ("1", "") else
                      r"^aten::(_to_copy|copy_|add|mul|sub|div|cat|stack|clone|where|fill_|zero_|index|neg|rsqrt|pow|mean|sum|exp|sigmoid|tanh|cumsum|arange)")
    cnt = collections.Counter()

    class _Src(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            nm = "aten::" + func.__name__.split(".")[0]
            if pat.search(nm) and any(isinstance(x, torch.Tensor) and x.is_cuda for x in args):
                fr = [f"{f.filename.split('kyojin_core/')[-1]}:{f.lineno}" for f in traceback.extract_stack() if "kyojin_core/" in f.filename][-2:]
                cnt[(nm, " <- ".join(reversed(fr)))] += 1
            return func(*args, **(kwargs or {}))
    with _Src():
        steps(1)
    torch.cuda.synchronize()
    print("SRCOPS (op, innermost kyojin_core frames) x count, one eager step")
    for (n, fr), c in cnt.most_common(50):
        print("SRCOPS %4d %-16s %s" % (c, n, fr[:200]))

if os.environ.get("BD_STACK"):
    p2 = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=True)
    with p2:
        steps(1)
        torch.cuda.synchronize()
    print("STACKS")
    print(p2.key_averages(group_by_input_shape=True, group_by_stack_n=0).table(sort_by="cuda_time_total", row_limit=60, max_name_column_width=40, max_shapes_column_width=60, max_src_column_width=170), flush=True)
