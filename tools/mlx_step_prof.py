"""Per-kernel profile of ONE plain decode step on MLX (1 user: Stepper.step_argmax, the server's plain loop; --users N: one batched step of N streams, BD.batch_step).

Prints: wall ms/step, command buffers (commits)/step, kernels (Metal dispatches)/step, kernel GPU us/step and the top kernels
(count/step, us/step). GPU side comes from libcbcount (Metal command-buffer hook: per-dispatch start/end times + kernel name).
With MLX_MAX_OPS_PER_BUFFER=1 every op is its own command buffer -> one dispatch per op: the exact per-kernel table (the same
method as the ROCm torch.profiler per-kernel table in tools/dec_step_prof.py). With the serving buffer size (tools/mlx_buffers.py
default) the same run gives the served wall ms/step.
usage: python tools/mlx_step_prof.py MODEL [--ctx 8192] [--steps 16] [--json out.json] [--top 24] [--users 1]
Env: MLX_MAX_OPS_PER_BUFFER (1 = per-kernel table), KYOJIN_CBCOUNT_LIB (libcbcount.dylib path), KYOJIN_MAC_SPEC=0.
"""
import argparse, collections, ctypes, json, os, re, statistics, sys, time

os.environ.setdefault("KYOJIN_MAC_SPEC", "0")
ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--steps", type=int, default=16)
ap.add_argument("--top", type=int, default=24)
ap.add_argument("--json", default="")
ap.add_argument("--users", type=int, default=1)
a = ap.parse_args()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.backends import mlx_buffers  # noqa: E402
mlx_buffers.apply()                                        # serving buffer size unless MLX_MAX_OPS_PER_BUFFER is set
import mlx.core as mx  # noqa: E402
from kyojin_core.engine import state_kinds  # noqa: E402,F401
from kyojin_core.server.mlx_engine import stepper_builder
from kyojin_core.server.mlx_meta import load_meta

LIB = os.environ.get("KYOJIN_CBCOUNT_LIB")
if not LIB:
    raise SystemExit("set KYOJIN_CBCOUNT_LIB to the libcbcount.dylib path")
L = ctypes.CDLL(LIB)
L.cb_commits.restype = ctypes.c_long
L.cb_ndisp.restype = ctypes.c_long
L.cb_ndisp.argtypes = [ctypes.c_long]
L.cb_times.argtypes = [ctypes.c_long, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
L.cb_disp.argtypes = [ctypes.c_long, ctypes.c_int]
L.cb_kname.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
L.cb_install()
L.cb_rec(1)

meta = load_meta(a.model)
fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
st = fac(meta.path, meta.cfg, cap=a.ctx + 4 * a.steps + 1024, chunk=8192)()
st.prefill([1000 + (i * 37) % 30000 for i in range(a.ctx)])
mx.synchronize()
if a.users > 1:
    from kyojin_core import device
    device.install("mlx")
    from kyojin_core.backends import mlx_batch_decode as BD
    lanes = [st] + [st.rebuild() for _ in range(a.users - 1)]
    for i, ln in enumerate(lanes):
        ln.drafter, ln.spec_depth, ln.aux = None, 0, ()
        if i:
            ln.prefill([1000 + (7 * i + j * 37) % 30000 for j in range(a.ctx)])
    mx.synchronize()
names = {}


def step(toks):
    if a.users == 1:
        return [int(st.step_argmax(toks))]
    am, _ = BD.batch_step(lanes, toks)
    return [int(x) for x in am.tolist()]


def kn(i):
    if i not in names:
        b = ctypes.create_string_buffer(256)
        L.cb_kname(i, b, 256)
        names[i] = b.value.decode() or f"k{i}"
    return names[i]


def norm(k):
    return re.sub(r"_m[1-9](?=_)|_vec__\d_\d|(?<=_)(?:5_[1-9])(?=_)", "_mN", k)


t = [1234 + i for i in range(a.users)]
for _ in range(4 if a.users == 1 else 12):                 # warm-up (first use of every kernel; a lane set is traced after a few steps)
    t = step(t)
    mx.synchronize()
R = max(1, a.steps)
acc = collections.defaultdict(lambda: [0.0, 0.0])
walls, commits_l, disp_l, gpu_l = [], [], [], []
for _ in range(R):
    c0 = L.cb_commits()
    w0 = time.perf_counter()
    t = step(t)
    mx.synchronize()
    walls.append((time.perf_counter() - w0) * 1e3)
    c1 = L.cb_commits()
    commits_l.append(c1 - c0)
    tot = 0.0
    nd = 0
    for q in range(c0, c1):
        a_, b_ = ctypes.c_double(), ctypes.c_double()
        L.cb_times(q, ctypes.byref(a_), ctypes.byref(b_))
        n = L.cb_ndisp(q)
        if n < 1 or b_.value <= a_.value or b_.value - a_.value > 1:
            continue
        ms = (b_.value - a_.value) * 1e3
        tot += ms
        ks = [k for k in (kn(L.cb_disp(q, i)) for i in range(n)) if k != "|"]      # "|" = a memory barrier, not a dispatch
        nd += len(ks)
        for k in map(norm, ks):
            acc[k][0] += ms / len(ks)
            acc[k][1] += 1.0
    gpu_l.append(tot)
    disp_l.append(nd)
wall = statistics.median(walls)
gpu = statistics.median(gpu_l)
n_k = statistics.median(disp_l)
rows = sorted(((v[0] / R, v[1] / R, k) for k, v in acc.items()), reverse=True)
print(f"MLX_STEP users {a.users} ctx {a.ctx} ops/buffer {os.environ.get('MLX_MAX_OPS_PER_BUFFER', 'default')} wall {wall:.3f} ms/step "
      f"buffers/step {statistics.median(commits_l):.1f} kernels/step {n_k:.1f} kernel-us/step {gpu * 1e3:.0f} gap {wall - gpu:.3f} ms", flush=True)
for ms, cnt, k in rows[:a.top]:
    print(f"  {cnt:6.1f} x {ms * 1e3:8.1f} us/step  {k[:140]}", flush=True)
if a.json:
    json.dump({"model": a.model, "users": a.users, "ctx": a.ctx, "ops_per_buffer": os.environ.get("MLX_MAX_OPS_PER_BUFFER"),
               "wall_ms": wall, "buffers_per_step": statistics.median(commits_l), "kernels_per_step": n_k, "kernel_us_per_step": gpu * 1e3,
               "kernels": [{"name": k, "per_step": c, "us_per_step": ms * 1e3} for ms, c, k in rows]}, open(a.json, "w"), indent=1)
