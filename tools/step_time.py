#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Where one SERVED decode step spends its time, any pack, any card (MLX, CUDA, ROCm): ms per operation, gaps between launches, host time between two
steps, and the launches that ran on a kernel of the framework instead of one of ours (with --sites: the code line that asked for each of them).
The step is the one the server runs: BatchGraphEngine / SessionPool.decode_batch with its captured graph, or the MLX stepper launched one step ahead.
  wall   one step, no tracer attached        busy  time with a kernel running          gaps  idle between the first and the last kernel of a step (at most wall - busy)
  host   wall - busy - gaps: nothing on the card between the last kernel of a step and the first of the next (0 when steps are launched ahead)
ROCm: torch.profiler sees no kernel there, so the steps run again under rocprofv3; MLX: again with one launch per command buffer. Both reload the pack.
A pack loaded once and timed many times, or two versions by turns: step_warm.py.
--rows 4x3: the verify pass of a drafted round instead, 4 users with 3 rows each (the pending token + 2 drafts), the tokens of the text itself; on MLX every
pass starts from the end of the prompts.
MLX: the kernels run one at a time, at a lower clock (2 to 3 times slower on M5 Ultra): read their times as shares of `busy`, the wall and busy lines as they are.
MLX: a row count may be pM, PpM or D+pM = a prompt pass of M new rows on a context of --ctx rows, of one user, of P users, or beside the next row of D users that decode; its GPU time
is also given by graph block (every block evaluated by itself) with the host time of each: the disk reads of a table are in it.
usage: step_time.py PACK [--rows 1,4,4x4,p4096,2+p4096] [--ctx 2048] [--steps 24] [--top 12] [--seq] [--sites] [--text FILE] [--json out.json]"""
import argparse
import collections
import contextlib
import ctypes
import glob
import json
import os
import random
import re
import statistics as st
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
# first match wins, on the kernel name
CLASSES = [(c, re.compile(r, re.I)) for c, r in (
    ("head", r"head_bf16|rh_head|lm_head|head_screen|head_rescore|argmax|argreduce"),
    ("router", r"router|tok_topk|moe_group|route"),
    ("experts", r"moe|expert|_(up|dn|gu)_gemv"),
    ("mixing", r"stream_|hc_|mhc|hyper"),
    ("scan/conv", r"_scan_k|conv|gdn|kda|cumsum|linattn"),
    ("attention", r"attn|sdpa|gqa|mla|dsa|qsa|swa|kv|rope|^void ka_|score|softmax"),
    ("norm", r"norm|rms"),
    ("products", r"fproj|gemv|gemm|exl3|linear|fq_|mm_|matmul|qmv|qmm"),
    ("copy/cast", r"copy|memcpy|memset|fillbuffer|astype"),
)]
FRAMEWORK = re.compile(r"at::native|rocclr|^Mem(cpy|set)|rocblas|cublas|tensile", re.I)


def klass(name):
    return next((c for c, r in CLASSES if r.search(name)), "other")


def foreign(name, mlx=False):
    """a kernel of the framework, not one of ours"""
    return not name.startswith("custom_kernel") if mlx else bool(FRAMEWORK.search(name))


def short(name):
    m = re.search(r"at::native::(?:\(anonymous namespace\)::)?(\w+?)(?:_kernel_cuda|Functor|Ops|_kernel)?[<(].*?(?:at::native::(?:binary_internal::)?(\w+))?", name)
    inner = re.findall(r"(\w+)_kernel_cuda|(\w+Functor\w*)|(\w+Ops)\b", name)
    if m and "at::native" in name:
        return "torch " + (next((x for t in inner[-1:] for x in t if x), "") or m.group(1))
    return re.sub(r"^void ", "", name)


def busy_span(step):
    """(busy, span) of one step [(start, end, name)], same unit; kernels may overlap"""
    busy = 0.0
    end = None
    for a, b, _ in sorted(step):
        busy += max(0.0, b - (a if end is None else max(a, end)))
        end = b if end is None else max(end, b)
    return busy, (end - min(s[0] for s in step)) if step else 0.0


def summary(wall_ms, steps, mlx=False, span=True):
    """steps: per step [(start_us, end_us, name)] -> the numbers of one row count. span False: the steps overlap or were cut, only the sums mean something"""
    n = max(1, len(steps))
    bs = [busy_span(s) for s in steps] or [(0.0, 0.0)]
    busy, sp = st.median(b for b, _ in bs) / 1e3, st.median(s for _, s in bs) / 1e3
    k = collections.defaultdict(lambda: [0, 0.0])
    for s in steps:
        done = float("-inf")                                                    # a buffer may open while the one it waits for still runs: a kernel is charged from the end of the
        for a, b, name in sorted(s, key=lambda x: x[1]):                      # kernels before it, so the lines add up to `busy`
            k[name][0] += 1
            k[name][1] += max(0.0, b - max(a, done))
            done = max(done, b)
    ks = sorted(({"name": q, "class": klass(q), "ours": not foreign(q, mlx), "per_step": c / n, "us": t / n} for q, (c, t) in k.items()), key=lambda d: -d["us"])
    idle = max(0.0, wall_ms - busy)
    gaps = min(idle, max(0.0, sp - busy)) if span else idle                     # a tracer stretches the gaps: never more than the untraced step has room for
    return {"wall_ms": wall_ms, "busy_ms": busy, "gaps_ms": gaps, "host_ms": idle - gaps, "launches": sum(map(len, steps)) / n, "kernels": ks}


def big_gaps(step, top=8):
    s = sorted(step)
    return sorted(((b[0] - a[1], short(a[2])[:44], short(b[2])[:44]) for a, b in zip(s, s[1:])), reverse=True)[:top]


def show(tag, r, top):
    print(f"\n== {tag}: wall {r['wall_ms']:.2f} ms = busy {r['busy_ms']:.2f} + gaps {r['gaps_ms']:.2f} + host {r['host_ms']:.2f}   {r['launches']:.0f} launches   {r.get('note', '')}")
    c = collections.defaultdict(lambda: [0, 0.0])
    for k in r["kernels"]:
        c[k["class"]][0] += k["per_step"]
        c[k["class"]][1] += k["us"]
    tot = sum(v[1] for v in c.values()) or 1
    for q, (m, us) in sorted(c.items(), key=lambda x: -x[1][1]):
        print(f"   {q:11s} {us / 1e3:8.3f} ms {100 * us / tot:5.1f} %  {m:6.1f} launches")
    print("   -- kernels")
    for k in r["kernels"][:top]:
        print(f"   {k['us']:9.1f} us {k['per_step']:6.1f} x {k['us'] / max(k['per_step'], 1e-9):8.2f}  {short(k['name'])[:96]}")
    if r.get("blocks_gpu"):
        g, h = r["blocks_gpu"], r["blocks_host"]
        print(f"   -- graph blocks: GPU ms (sum {sum(v[1] for v in g.values()):.1f}), launches, host ms (sum {sum(v[1] for v in h.values()):.1f}), calls")
        for q in sorted({*g, *h}, key=lambda q: -g.get(q, (0, 0))[1]):
            (n, ms), (m, hm) = g.get(q, (0, 0.0)), h.get(q, (0, 0.0))
            print(f"   {q[:40]:40s} {ms:9.2f} {n:7.0f} {hm:9.2f} {m:5.0f}")
    f = [k for k in r["kernels"] if not k["ours"]]
    print(f"   -- not on a kernel of ours: {sum(k['us'] for k in f) / 1e3:.3f} ms, {sum(k['per_step'] for k in f):.0f} launches")
    for k in f[:top]:
        print(f"   {k['us']:9.1f} us {k['per_step']:6.1f} x  {short(k['name'])[:96]}")
    if r.get("big_gaps"):
        print("   -- longest gaps, us")
        for g, a, b in r["big_gaps"]:
            print(f"   {g:9.1f}  {a} -> {b}")


def share(path, user, users, ctx):
    """the text of one user: the start of its own equal share of the file (random words send every user to the same few experts)"""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        f.seek(size * user // users)
        return f.read(min(size // users, 8 * ctx)).decode("utf-8", "ignore")


def prompt(R):
    """"p512" -> (0 decoders, 1 reader, 512 rows a reader), "2+p512" -> (2, 1, 512), "2p256" -> (0, 2, 256), None = not a prompt pass"""
    d, _, q = str(R).rpartition("+")
    n, p, m = q.partition("p")
    return (int(d or 0), int(n or 1), int(m)) if p else None


def users_rows(R):
    """(users, rows a user) of a --rows entry: 4 or 4x3; a prompt pass: (its decoders + readers, its rows)"""
    if (p := prompt(R)) is not None:
        return p[0] + p[1], p[1] * p[2]
    u, _, m = str(R).partition("x")
    return int(u), int(m or 1)


def growth(res, top):
    """one line per kernel: launches and us at every row count, by the time the widest step adds over the narrowest"""
    Rs = sorted(res, key=lambda R: (users_rows(R)[1] > 1, users_rows(R)))
    at = {R: {k["name"]: k for k in res[R]["kernels"]} for R in Rs}
    zero = {"us": 0.0, "per_step": 0.0}
    names = sorted({n for R in Rs for n in at[R]}, key=lambda n: at[Rs[0]].get(n, zero)["us"] - at[Rs[-1]].get(n, zero)["us"])
    print("\n== growth with the rows: launches / us at rows " + ", ".join(map(str, Rs)))
    for n in names[:top]:
        print("   " + "  ".join("%6.1f /%8.1f" % (k["per_step"], k["us"]) for k in (at[R].get(n, zero) for R in Rs)) + "  " + short(n)[:96])


# ------------------------------------------------------------------------------------------------------------------------------------------ torch
class TorchSteps:
    """a pack loaded once behind the server's engine; use(R) = R users with a prompt read, step() = one served greedy step of them, rewind() = every user back at the end of its prompt"""

    def __init__(self, a, rows, room):
        from kyojin_core.backends import torch_sampler
        from kyojin_core.engine.pick import pick_rows
        from kyojin_core.server.batch_engine import BatchGraphEngine
        from kyojin_core.server.graph_engine import load_pack
        from kyojin_core.spec.state_iface import head_pick
        os.environ.setdefault("KYOJIN_KV_DISK_OFF", "1")
        self.a, self.users, self._head = a, max(u for u, _ in map(users_rows, rows)), head_pick
        self._pick = lambda lg: pick_rows([None] * len(lg), list(lg.values()), None, torch_sampler)      # the server's pick: one launch, one read
        self.pk = load_pack(a.pack, "cuda", None)
        self.eng = BatchGraphEngine.from_pack(self.pk, a.ctx + room, slots=self.users)
        self.pool = pool = self.eng.pool
        if self.eng.sid is not None:
            pool.close(self.eng.sid)
        pool.max_sessions = self.users
        self.rng, self.lanes, self.ids, self.fed, self.nxt = random.Random(0), [], {}, {}, {}
        self.verify, self.depth, self.more = None, max([u for _, u in map(users_rows, rows)]), {}

    def use(self, R):
        a, enc, (R, M) = self.a, self.pk.tokenizer.encode, users_rows(R)
        while len(self.lanes) < R:
            ids = enc(share(a.text, len(self.lanes), self.users, a.ctx)) if a.text else []
            while len(ids) < a.ctx:
                ids += enc(" ".join(self.rng.choice(WORDS) for _ in range(512)))
            s = self.pool.open()
            self.ids[s], self.fed[s], self.more[s] = ids[:a.ctx], ids[:a.ctx], ids[a.ctx:] or ids
            self.pool.prefill(s, self.ids[s])
            self.lanes.append(s)
        self.nxt = {s: self.nxt.get(s, self.ids[s][-1]) for s in self.lanes[:R]}
        self.verify = self._verifier(M) if M > 1 else None

    def _verifier(self, M):
        """the graph the server verifies M rows a user with (backends/lane_store_torch.spec_plan), without the drafter"""
        from kyojin_core.backends.cuda.graph_decode import BatchGraphDecode
        from kyojin_core.spec.state_iface import arm_states, verify_pass
        ex = [self.pool.sess[s]["ex"] for s in self.nxt]
        if self.pool.__dict__.get("_bg"):
            self.pool._bg = None                                       # arming may move the states of the plain graphs
        for e in ex:
            arm_states(e.state, self.depth)
        return M, BatchGraphDecode(ex, warmups=1, rows=M, wrap=verify_pass)

    def _verify(self):
        """one verify pass, every row kept: the next one goes on behind it"""
        from kyojin_core.graph.head_screen import max_rows
        from kyojin_core.graph.token_guard import token_argmax
        (M, graph), at = self.verify, self.__dict__.setdefault("at", 0)
        self.at += M
        toks = [[self.more[s][(at + j) % len(self.more[s])] for j in range(M)] for s in self.nxt]
        pos = [int(self.pool.sess[s]["pos"]) for s in self.nxt]
        with self._head(M * len(toks) <= max_rows()):
            top = token_argmax(graph.run([t for row in toks for t in row], pos))
        top.tolist()
        for s, t, p in zip(self.nxt, toks, pos):
            self.fed[s] += t
            self.pool.sess[s]["pos"] = p + M

    def step(self):
        if self.verify is not None:
            return self._verify()
        pool, nxt = self.pool, self.nxt
        for s, t in nxt.items():
            self.fed[s].append(t)
        with self._head():                                             # a greedy round, as backends/lane_store_torch.decode runs it
            lg = (pool.decode_batch if len(nxt) > 1 or pool._graph_ok(1) else pool.decode_round)(nxt)
        self.nxt = dict(zip(lg, self._pick(lg)))

    def rewind(self):
        """True when the states went back in place (the captured graphs stay)"""
        from kyojin_core.spec.state_iface import mark_prefix
        whole = True
        for s in self.nxt:
            ids = self.ids[s]
            n = self.pool.reuse_prefix(s, ids + [0], self.fed[s])
            self.fed[s] = list(ids)
            if n < len(ids):                                           # a state that cannot go back: the prompt again, marked at its end for the next time
                self.pool.prefill(s, ids[n:])
                mark_prefix(self.pool.sess[s], ids)
                whole = False
            self.nxt[s] = ids[-1]
        return whole

    def read(self, R, n):
        """ms of n steps of R users, always the same steps: from the end of the prompts"""
        self.use(R)
        for _ in range(4 if self.rewind() else 8):
            self.step()
        w = []
        for _ in range(n):
            t = time.perf_counter()
            self.step()
            w.append((time.perf_counter() - t) * 1e3)
        return w

    def why(self, R):
        R = users_rows(R)[0]
        return "" if self.pool._graph_ok(R) else "NO CAPTURED GRAPH: " + refusal(self.pk.backend, R)

    def traced(self, n):
        """CUDA: n steps under the profiler -> per step [(start_us, end_us, kernel)]"""
        import torch
        from torch.profiler import ProfilerActivity, profile
        steps = []
        for _ in range(n):
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                self.step()
                torch.cuda.synchronize()
            steps.append([(e.time_range.start, e.time_range.end, e.name) for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA])
        return steps


def torch_run(a, rows, marks=None):
    """one process on the card: yields (rows, wall ms, steps or None). marks: a list, filled with the clock windows of the traced steps (rocprofv3 reads the kernels)"""
    import torch
    T = TorchSteps(a, rows, 4 * a.steps * sum(users_rows(R)[1] for R in rows) + 512)
    step, hip, out = T.step, bool(getattr(torch.version, "hip", None)), {}
    for R in rows:
        T.use(R)
        for _ in range(8):
            step()
        w = []
        for _ in range(a.steps):
            t = time.perf_counter()
            step()
            w.append((time.perf_counter() - t) * 1e3)
        steps = None
        if marks is not None:
            for _ in range(a.prof):
                torch.cuda.synchronize()
                t0 = [time.clock_gettime_ns(c) for c in (time.CLOCK_BOOTTIME, time.CLOCK_MONOTONIC)]
                step()
                torch.cuda.synchronize()
                marks.append((R, t0, [time.clock_gettime_ns(c) for c in (time.CLOCK_BOOTTIME, time.CLOCK_MONOTONIC)]))
        elif not hip:
            steps = T.traced(a.prof)
        out[R] = (st.median(w), steps, T.why(R))
        print(f"[step_time] rows {R}: {out[R][0]:.2f} ms", file=sys.stderr, flush=True)                 # a run that is cut keeps what it had
        if a.sites and marks is None:
            sites(torch, T.pool, step, R, a.top)
    return out


def refusal(be, rows):
    """which parts of the capture verdict say no"""
    no = [str(be._graph_why)] if getattr(be, "_graph_why", None) else []
    if not getattr(be, "_weights_graph_ok", True):
        no.append("the weights plan (stored format of the experts)")
    if rows > 1 and not getattr(be, "_graph_multi_ok", True):
        no.append("a node that captures one row only")
    return ", ".join(no) or "the environment (backend table: capture_env)"


def sites(torch, pool, step, R, top):
    """one step without its captured graph: every launch of a framework kernel, by the line of kyojin_core that asked for it"""
    from torch.utils._python_dispatch import TorchDispatchMode
    seen = collections.Counter()

    def ptrs(x, acc):
        if isinstance(x, torch.Tensor):
            if x.is_cuda:
                acc.add(x.untyped_storage().data_ptr())
        elif isinstance(x, (list, tuple)):
            for y in x:
                ptrs(y, acc)
        return acc

    class Spy(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            r = func(*args, **(kwargs or {}))
            name = func._schema.name.split("::")[-1]
            if func._schema.name.startswith("aten::") and name not in ("empty", "empty_like", "new_empty", "empty_strided"):
                new = ptrs(r, set()) - ptrs(list(args), set())
                if new or (name.endswith("_") and ptrs(r, set())) or name.endswith("_out") or name == "_local_scalar_dense":
                    f, where, block = sys._getframe(1), [], ""
                    while f is not None:
                        p = f.f_code.co_filename
                        if "kyojin_core/" in p and len(where) < 2:
                            where.append(f"{p.split('kyojin_core/')[-1]}:{f.f_lineno}")
                        if not block and hasattr(f.f_locals.get("n"), "block"):
                            block = f.f_locals["n"].block
                        f = f.f_back
                    seen[(name, block, " < ".join(where))] += 1
            return r

    ok, pool._graph_ok = pool._graph_ok, lambda *_a, **_k: False
    try:
        step()
        with Spy():
            step()
        print(f"\n== rows {R}: framework launches of one step without its graph, by code line: {sum(seen.values())}")
        for (name, block, where), c in seen.most_common(2 * top):
            print(f"   {c:5d}  {name:22s} {block[:26]:26s} {where}")
    except Exception as e:                                                  # noqa: BLE001: the table above stands without it
        print("   sites:", type(e).__name__, str(e)[:160])
    finally:
        pool._graph_ok = ok


def child(kind, d, env=None, wrap=()):
    """this command again in its own process, so that two copies of a pack are never resident: what it dumps in d/<kind>.json"""
    f = f"{d}/{kind}.json"
    r = subprocess.run([*wrap, sys.executable, os.path.abspath(__file__), *sys.argv[1:]], env={**os.environ, **(env or {}), "STEP_TIME_CHILD": kind, "STEP_TIME_OUT": f},
                       stdout=subprocess.DEVNULL if wrap else None, stderr=subprocess.PIPE if wrap else None, text=True)
    if not os.path.exists(f):
        raise SystemExit(f"step_time: the {kind} run failed (rc {r.returncode}) {(r.stderr or '')[-600:]}")
    return json.load(open(f))


def tmp():
    return tempfile.TemporaryDirectory(prefix="step_time-", dir=os.environ.get("DEC_PROF_DIR") or os.path.expanduser("~"))


def traced(d):
    """ROCm: the same steps under rocprofv3 -> {rows: steps}"""
    import csv
    site = glob.glob(os.path.join(sys.prefix, "lib/python3*/site-packages/_rocm_sdk_devel/bin/rocprofv3"))
    marks = child("marks", d, wrap=[site[0] if site else "rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", d, "-o", "k", "--"])
    f = glob.glob(d + "/**/*kernel_trace.csv", recursive=True)
    if not f:
        raise SystemExit("rocprofv3 gave no kernel trace")
    K = sorted((int(x["Start_Timestamp"]), int(x["End_Timestamp"]), x["Kernel_Name"]) for x in csv.DictReader(open(f[0])))
    cut = {c: [[k for k in K if t0[c] <= k[0] <= t1[c]] for _, t0, t1 in marks] for c in (0, 1)}
    c = max(cut, key=lambda q: sum(map(len, cut[q])))                       # the clock rocprofv3 stamps with
    if not any(cut[c]):
        raise SystemExit("rocprofv3: no kernel inside the marked steps")
    out = collections.defaultdict(list)
    for (R, _, _), s in zip(marks, cut[c]):
        out[R].append([(b / 1e3, e / 1e3, name) for b, e, name in s])
    return out


def torch_main(a, rows):
    import torch
    kind = os.environ.get("STEP_TIME_CHILD")
    if kind == "marks":
        marks = []
        torch_run(a, rows, marks)
        json.dump(marks, open(os.environ["STEP_TIME_OUT"], "w"))
        return None
    if kind == "wall":
        json.dump({R: (w, why) for R, (w, _, why) in torch_run(a, rows).items()}, open(os.environ["STEP_TIME_OUT"], "w"))
        return None
    if getattr(torch.version, "hip", None):
        with tmp() as d:
            wall, tr = child("wall", d), traced(d)
        res = {R: (w, tr[R], why) for R in rows for w, why in [wall[str(R)]]}
    else:
        res = torch_run(a, rows)
    out = {}
    for R, (w, steps, why) in res.items():
        out[R] = summary(w, steps)
        out[R].update(big_gaps=big_gaps(steps[-1]), note=why, seq=[(round(b - steps[-1][0][0], 2), round(e - b, 2), n) for b, e, n in steps[-1]])
    return out


# -------------------------------------------------------------------------------------------------------------------------------------------- MLX
def cb_lib():
    lib = os.environ.get("KYOJIN_CBCOUNT_LIB") or os.path.join(HERE, "cbcount", "libcbcount.dylib")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(os.path.join(HERE, "cbcount", "cbcount.mm")):
        subprocess.run(["clang++", "-O2", "-std=c++17", "-fobjc-arc", "-dynamiclib", "-framework", "Metal", "-framework", "Foundation", os.path.join(HERE, "cbcount", "cbcount.mm"), "-o", lib], check=True)
    L = ctypes.CDLL(lib)
    D = ctypes.POINTER(ctypes.c_double)
    L.cb_commits.restype = L.cb_ndisp.restype = L.cb_kept.restype = ctypes.c_long
    L.cb_ndisp.argtypes, L.cb_times.argtypes = [ctypes.c_long], [ctypes.c_long, D, D]
    L.cb_disp.argtypes, L.cb_kname.argtypes = [ctypes.c_long, ctypes.c_int], [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    L.cb_install()
    L.cb_rec(1)
    return L


class MlxSteps:
    """the MLX twin of TorchSteps: one stepper per user on one copy of the weights"""

    def __init__(self, a, rows, room):
        os.environ.setdefault("KYOJIN_MAC_SPEC", "0")
        from kyojin_core.backends import mlx_buffers
        mlx_buffers.apply()                                                   # as the server, before mlx.core is imported
        from kyojin_core import device
        from kyojin_core.engine import state_kinds  # noqa: F401
        from kyojin_core.server.mlx_engine import stepper_builder
        from kyojin_core.server.mlx_meta import load_meta
        device.install("mlx")
        meta = load_meta(a.pack)
        fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
        self.a, self.users, self.meta, self.marks = a, max(users_rows(R)[0] for R in rows), meta, {}
        self.lanes = [fac(meta.path, meta.cfg, cap=a.ctx + room, chunk=8192)()]
        self.more, self.told = None, 0                                        # the text after the reader's context, the rows of it already used

    def verify(self, L, M):
        """one verify pass of L users x M rows, as spec/round.run_batch asks for it (sampled lanes: the logits come back), then rewound to its first row as a
        round that accepts nothing, outside the clock"""
        import mlx.core as mx
        from kyojin_core.backends import mlx_batch_decode as BD
        from kyojin_core.spec.state_iface import snapshot_states
        self.use(L)
        on = self.lanes[:L]
        BD.flush_pool()
        toks = [(self.meta.tokenizer.encode(share(self.a.text, i, self.users, 9 * self.a.ctx))[self.a.ctx:] if self.a.text else [])[:64] or [1234 + i] for i in range(L)]
        at, end = [0], [s.snapshot() for s in on]

        def run(_):
            i, at[0] = at[0] % 8, at[0] + 1
            if at[0] > 1 and i == 0:                                          # back to the end of the prompts now and then: a long run would not fit
                BD.flush_pool()
                for s, q in zip(on, end):
                    s.restore(q)
            rows = [[t[(i * M + j) % len(t)] for j in range(M)] for t in toks]
            for s, r in zip(on, rows):
                s._mark = (s.ex.state, snapshot_states(s.ex.state, light=True), s.n, list(r))
            mx.synchronize()
            self.t0, self.u0 = time.perf_counter(), time.thread_time()
            out = self.last = [on[0].step(rows[0], rows="all")] if L == 1 else BD.batch_verify(on, rows, greedy=False)[0]      # one user: the pass of spec/stepper_spec
            mx.eval(*out)
            self.t1, self.u1 = time.perf_counter(), time.thread_time()
            for s in on:
                s.rewind(s._mark[2] + 1)
            return None
        return run

    def read_prompt(self, D, P, M):
        """one prompt pass as the wave runs it (backends/lane_store_mlx prefill / mixed), always on the same context, every time on the next rows of the text: rows
        read before would find their table rows in memory"""
        import mlx.core as mx
        from kyojin_core.backends import mlx_batch_decode as BD
        from kyojin_core.engine import ced as CED
        from kyojin_core.engine.graph_decode_ops import bound
        self.use(str(D + P))
        on = [*self.lanes[P:D + P], *self.lanes[:P]]
        BD.flush_pool()
        snaps = [s.snapshot() for s in on]
        if self.more is None:
            ids = self.meta.tokenizer.encode(share(self.a.text, 0, self.users, 64 * self.a.ctx + (1 << 20)))[self.a.ctx:] if self.a.text else []
            self.more = ids or [1000 + (j * 7919) % 30000 for j in range(1 << 18)]

        def run(_, prof=None):
            BD.flush_pool()
            for s, q in zip(on, snaps):
                s.restore(q)
            mx.synchronize()
            i, self.told = self.told, self.told + P * M
            if self.told + M > len(self.more):
                raise SystemExit("step_time: the text is too short for this many prompt rows")
            parts, ahead = [self.more[i + k * M:i + (k + 1) * M] for k in range(P)], self.more[i + M:i + 2 * M]
            self.t0 = time.perf_counter()
            half = D + P == 1 and M > on[0].half_tail > 0            # alone and more to read: the pass ends at the midpoint of the graph (engine/ced.py)
            if D + P == 1 and prof is None:
                out = on[0].prefill(parts[0], ahead=ahead, follow=M)
                mx.eval([] if out is None else out)
            elif half:
                with bound(on[0].ex.be, _ced_half=True), contextlib.suppress(CED.HalfRead):
                    BD.batch_prefill(on, parts, "none", prof=prof)
                on[0]._eval_state(None)
            else:
                out, _ = BD.batch_prefill(on, [[1234 + j] for j in range(D)] + parts, list(range(D)) or [0], return_logits=True, prof=prof)
                mx.eval(out)
        return run

    def use(self, R):
        """(one step that waits for its tokens, one launched ahead or None, the first tokens) of R users"""
        import mlx.core as mx
        from kyojin_core.backends import mlx_batch_decode as BD
        if (p := prompt(R)) is not None:
            return self.read_prompt(*p), None, None
        L, M = users_rows(R)
        if M > 1:
            return self.verify(L, M), None, None
        R = L
        while len(self.lanes) < R:
            self.lanes.append(self.lanes[0].rebuild())
        on = self.lanes[:R]
        for i, s in enumerate(on):
            if s.n == 0:
                ids = self.meta.tokenizer.encode(share(self.a.text, i, self.users, self.a.ctx))[:self.a.ctx] if self.a.text else []
                s.prefill(ids + [1000 + (7 * i + j * 37) % 30000 for j in range(self.a.ctx - len(ids))])
        mx.synchronize()
        if R == 1:
            s = on[0]
            return lambda t: [int(s.step_argmax(t))], (lambda t: s.launch_argmax(t[0] if isinstance(t, list) else t)) if s.pipeline_ok() else None, [1234]
        from kyojin_core.spec.state_iface import head_pick

        def greedy(f, t):
            with head_pick():                                                 # a greedy wave, as backends/lane_store_mlx.decode runs it: the head may be screened
                return f(on, t)
        return lambda t: [int(x) for x in greedy(BD.batch_step, t)[0].tolist()], lambda t: greedy(BD.batch_launch, t), [1234 + i for i in range(R)]

    def read(self, R, n):
        """ms of n steps of R users, always the same steps: from the end of the prompts"""
        import mlx.core as mx
        sync, ahead, tok = self.use(R)
        for i, s in enumerate(self.lanes[:R]):
            if i in self.marks:
                s.restore(self.marks[i])
            self.marks[i] = s.snapshot()
        for _ in range(4):
            tok = sync(tok)
        fly = ahead(tok) if ahead else None
        self.ahead = fly is not None
        at = []                                                               # when each step was in: launched ahead, a step ends where the next one ends less its time
        for i in range(n + 4):
            if fly is None:
                tok = sync(tok)
            else:
                nx = ahead(fly)
                if nx is None:
                    raise RuntimeError(f"rows {R}: the step launched ahead was refused after {i} steps")
                fly.tolist()
                fly = nx
            at.append(time.perf_counter())
        if fly is not None:
            fly.tolist()
        mx.synchronize()
        return [(y - x) * 1e3 for x, y in zip(at[3:], at[4:])]

    def why(self, R):
        return "" if self.ahead else "steps NOT launched ahead"


class Blocks(dict):
    """the `prof` dict of a lazy pass (graph/round_pass._Watch): the command buffers each graph block committed"""

    def __init__(self, commits):
        super().__init__()
        self.commits, self.at, self.cuts = commits, commits(), []

    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        if not k.startswith(("#", "_")):
            c = self.commits()
            self.cuts.append((k, self.at, c))
            self.at = c


def mlx_main(a, rows):
    kind = os.environ.get("STEP_TIME_CHILD")
    if kind is None:
        env = {"MLX_MAX_OPS_PER_BUFFER": "0"}                                  # MLX commits once a buffer holds MORE launches than this
        if a.keep:                                                            # one load of the pack per call: a lock that is short lends itself twice
            os.makedirs(a.keep, exist_ok=True)
            todo = [k for k in ("wall", "kernels") if not os.path.exists(f"{a.keep}/{k}.json")]
            if todo:
                child(todo[0], a.keep, env if todo[0] == "kernels" else None)
            if todo[1:]:
                raise SystemExit(f"step_time: {todo[0]} is in {a.keep}; the same command again runs {todo[1]}")
            wall, alone = (json.load(open(f"{a.keep}/{k}.json")) for k in ("wall", "kernels"))
        else:
            with tmp() as d:
                wall, alone = child("wall", d), child("kernels", d, env)
        for R, r in wall.items():
            if prompt(R) is not None:
                alone[R], r["blocks_gpu"] = alone[R]
            r["kernels"] = summary(0.0, [[tuple(x) for x in s] for s in alone[R]], mlx=True)["kernels"]
            r["note"] += f"  (each kernel alone in its buffer: {sum(x['us'] for x in r['kernels']) / 1e3:.2f} ms)"
        return wall
    one = kind == "kernels"                                                   # one launch per command buffer, each waited for before the next = the time of each kernel
    L = cb_lib()
    L.cb_serial(int(one))
    names, bars, order = {}, collections.Counter(), []

    def kname(i):
        if i not in names:
            b = ctypes.create_string_buffer(256)
            L.cb_kname(i, b, 256)
            names[i] = b.value.decode() or f"k{i}"
        return names[i]

    def buffers(c0, c1):
        if c1 - c0 > L.cb_kept():
            raise SystemExit(f"step_time: {c1 - c0} buffers between two reads, the counter keeps {L.cb_kept()}: fewer --steps")
        out = []
        order.clear()
        for q in range(c0, c1):
            x, y = ctypes.c_double(), ctypes.c_double()
            L.cb_times(q, ctypes.byref(x), ctypes.byref(y))
            ks = []
            for i in range(L.cb_ndisp(q)):
                if (k := kname(L.cb_disp(q, i))) != "|":
                    ks.append(k)
                    order.append(k)
                elif ks:                                                      # "|" = a barrier, not a launch: MLX sets it after the pipeline of the kernel that waits
                    bars[ks[-1]] += 1
                    order[-1] = "| " + ks[-1]
            if one and len(set(ks)) > 1:                                      # one operation, several kernels: their time cannot be told apart
                ks = [" + ".join(dict.fromkeys(ks))]
            if ks and y.value > x.value:
                d = (y.value - x.value) * 1e6 / len(ks)
                out += [(x.value * 1e6 + i * d, x.value * 1e6 + (i + 1) * d, k) for i, k in enumerate(ks)]
        return out

    M = MlxSteps(a, rows, 4 * a.steps * len(rows) + 1024 + max(users_rows(R)[1] for R in rows))
    import mlx.core as mx
    out = {}
    for R in sorted(rows, key=users_rows):
        sync, ahead, tok = M.use(R)
        reads = prompt(R) is not None
        if reads:
            from kyojin_core.weights.rowtable import STATS as disk
        for _ in range(2 if reads else 10):
            tok = sync(tok)
        note = ""
        bars.clear()
        fly = ahead(tok) if ahead and not one else None
        w = []
        if fly is None:                                                       # each step waits for its token
            note = "" if one else "steps NOT launched ahead"
            steps, bufs, cpu = [], [], []
            d0 = dict(disk) if reads else {}
            for _ in range(a.prof if one or reads else a.steps):
                c0, t = L.cb_commits(), time.perf_counter()
                M.t0, M.u0, M.t1, M.u1, u = None, None, None, None, time.thread_time()
                tok = sync(tok)
                w.append(((M.t1 or time.perf_counter()) - (M.t0 or t)) * 1e3)
                cpu.append(((M.u1 or time.thread_time()) - (M.u0 or u)) * 1e3)
                mx.synchronize()
                c1 = L.cb_commits()
                bufs.append(range(c0, c1))
                steps.append(buffers(c0, c1))
            whole = None
            if reads:                                                         # what the row tables on disk did
                note += "  a pass: " + ", ".join(f"{k} {(v - d0.get(k, 0)) / a.prof:.4g}" for k, v in disk.items() if v != d0.get(k, 0)) + f"  walls {[round(x) for x in w]}"
            if reads:                                                         # the same pass by graph block: GPU ms one launch a buffer, or the host ms of its build
                parts = collections.defaultdict(lambda: [0, 0.0])
                for _ in range(max(1, a.prof // 2)):
                    prof = Blocks(L.cb_commits)
                    if not one:
                        prof["_build_only"] = True
                    sync(None, prof=prof)
                    mx.synchronize()
                    if one:
                        for k, c0, c1 in [*prof.cuts, ("(the end: states, taps)", prof.at, L.cb_commits())]:
                            ks = buffers(c0, c1)
                            parts[k][0] += len(ks)
                            parts[k][1] += busy_span(ks)[0] / 1e3 if ks else 0.0
                    else:
                        for k, v in prof.items():
                            if not k.startswith(("#", "_")):
                                parts[k][0] += prof["#" + k]
                                parts[k][1] += v * 1e3
                blocks = {k: [n / max(1, a.prof // 2), ms / max(1, a.prof // 2)] for k, (n, ms) in parts.items()}
        else:
            for i in range(a.steps + 4):
                if i == 4:
                    c0 = L.cb_commits()
                    t, u = time.perf_counter(), time.thread_time()
                nx = ahead(fly)
                if nx is None:
                    raise SystemExit(f"rows {R}: the step launched ahead was refused after {i} steps")
                fly.tolist()
                fly = nx
            w.append((time.perf_counter() - t) * 1e3 / a.steps)
            cpu = [(time.thread_time() - u) * 1e3 / a.steps]
            c1 = L.cb_commits()
            fly.tolist()
            mx.synchronize()
            steps, whole = None, buffers(c0, c1)
        if one:
            out[R] = (steps, blocks) if reads else steps
            continue
        r = summary(st.median(w), steps or [whole], mlx=True, span=steps is not None)
        if whole:
            for q in ("busy_ms", "launches"):
                r[q] /= a.steps
            r["gaps_ms"] = max(0.0, r["wall_ms"] - r["busy_ms"])
            r["host_ms"] = 0.0
        r["note"] = note
        if reads:
            r["blocks_host"] = blocks
        r["cpu_ms"] = st.median(cpu)                                          # of the thread that builds the step, waits not counted
        r["buffers"] = (c1 - c0) / a.steps if whole else st.median(map(len, bufs))
        r["barriers"] = {k: v / a.steps for k, v in bars.items()}
        r["order"] = list(order) if steps else []                             # the launches of the last step, "| " = one that waits behind a barrier
        out[R] = r
    json.dump(out, open(os.environ["STEP_TIME_OUT"], "w"))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    A = ap.add_argument
    A("pack")
    A("--rows", default="1", help="users of a step, several with commas; LxM = a verify pass of L users x M rows")
    A("--ctx", type=int, default=2048)
    A("--steps", type=int, default=24)
    A("--prof", type=int, default=6, help="traced steps")
    A("--top", type=int, default=12)
    A("--seq", action="store_true", help="the last traced step, launch by launch (torch)")
    A("--sites", action="store_true", help="torch: the code line of every framework launch")
    A("--text", default="", help="a text file, every user reads its own share of it (default: look-alike or random prompts, which hide the growth of the experts)")
    A("--json", default="")
    A("--keep", default="", help="MLX: a folder for the two halves of the work (each loads the pack once): one half per call, the table once both are there")
    a = ap.parse_args()
    a.pack = os.path.expanduser(a.pack)
    if not os.path.exists(a.pack):
        a.pack = os.path.expanduser("~/models/" + a.pack)
    sys.path.insert(0, os.environ.get("BD_SRC") or os.path.dirname(HERE))
    rows = sorted((int(x) if x.isdigit() else x for x in a.rows.split(",")), key=lambda R: (users_rows(R)[1] > 1, users_rows(R)))      # verify passes last: they arm the states
    r = (mlx_main if sys.platform == "darwin" else torch_main)(a, rows)
    if r is None:                                                            # a child: its numbers are in STEP_TIME_OUT
        return
    for R, v in r.items():
        show(f"{os.path.basename(a.pack.rstrip('/'))} rows {R} ctx {a.ctx}", v, a.top)
        if a.seq:
            for i, (t, d, n) in enumerate(v.get("seq", ())):
                print(f"SEQ {i:5d} {t:10.1f} {d:8.1f}  {short(n)[:100]}")
    if len(r) > 1:
        growth(r, a.top)
    if a.json:
        json.dump({"pack": a.pack, "ctx": a.ctx, "rows": r}, open(a.json, "w"))


if __name__ == "__main__":
    main()
