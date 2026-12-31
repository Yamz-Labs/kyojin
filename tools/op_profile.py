#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One op profiler for every backend (Metal/MLX, HIP, CUDA, CPU torch_ref): per (machine, model, goal, ctx) one JSON in the op_profile schema v1
(docs/OP_PROFILE_SCHEMA.md), rendered by tools/optable_gen.py into optable/<machine>_<model>.md.

Rows = op classes from the graph catalog (opprof/cost.py: dense_linear by stored format, moe_router, moe_experts, attention mla/gqa/sliding/pool,
norm, rope, mhc, lm_head + sampler, glue, launch_gaps, host_syncs). Per class: measured ms, count (kernels on GPU, node calls elsewhere), bytes read
and FLOPs of the pass (floors are bytes / bandwidth for decode, FLOPs / peak for prefill; optable_gen derives floor and lost), exact_rows (R-row
pass vs R single-row passes, node by node, bitwise, only where the node's inputs agree).

Method: the model runs EAGER through kyojin_core.graph.exec.Executor (node by node, the compiled / fused step paths are not what is timed); the
timer rides on the executor's existing `hook` (opprof/timers.py; numerics untouched). Per ctx the KV is filled once by a chunked prefill, its state
snapshotted (copy.deepcopy per slot, copy.copy fallback, type kept: MLA states are objects, SWA pools dicts) and restored before every pass, so every
pass of a goal runs at exactly that ctx.

usage:
  python tools/op_profile.py --fake-tiny moe --device cpu --modes decode,rows:4,prefill:256 --ctx 64,256 --machine mac --out ~/work/optable/json
  python tools/op_profile.py --pack PACK --device rocm --modes decode,rows:4,rows:8,prefill:2048 --ctx 2048,8192 --machine strix
  python tools/op_profile.py --pack PACK --device mlx --weights-factory pkg.mod:fn --modes decode,rows:4,rows:8,prefill:2048 --ctx 2048,32768 --machine mac
Chips (table names): strix, mac, rtx. --bw-gbs / --tflops override the --calibrate probe (stored in the JSON either way)."""
from __future__ import annotations

import argparse, collections, contextlib, copy, datetime, glob, importlib, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))

import mac_ceiling_profile as cp  # noqa: E402
from opprof import cost as C  # noqa: E402
from opprof import timers as TM  # noqa: E402

GOALS = ("decode_t1", "decode_rows", "prefill")
BACKEND_NAME = {"cpu": "cpu", "cuda": "cuda", "rocm": "hip", "mlx": "metal"}
_SECRET = re.compile(r"TOKEN|KEY|SECRET|PASS|AUTH", re.I)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------------------------------------- model wiring
class Model:
    """everything a pass needs, backend neutral. xp: 'torch' | 'mlx'"""

    def __init__(self, graph, backend, weights, new_state, *, xp, device, name, pack=None, info=None, deep=True, kv_elt=2, mx=None):
        self.g, self.be, self.w, self.new_state, self.xp, self.device, self.name, self.pack = graph, backend, weights, new_state, xp, device, name, pack
        self.deep, self.kv_elt, self.mx = deep, kv_elt, mx
        self._info, self._cache = info, {}
        if xp == "torch":
            import torch
            self.torch = torch

    def info(self, name):
        if name not in self._cache:
            r = self._info(name) if self._info else None
            self._cache[name] = r if r is not None else C.runtime_info(self.w(name))
        return self._cache[name]

    def ids(self, xs):
        if self.xp == "mlx":
            return self.mx.array(list(xs), dtype=self.mx.int32)
        return self.torch.tensor(list(xs), dtype=self.torch.long, device=self.device)

    def sync(self):
        if self.xp == "torch" and self.device != "cpu":
            self.torch.cuda.synchronize()
        elif self.xp == "mlx" and self.mx is not None:
            self.mx.synchronize()

    def sample(self, logits):
        """greedy sampler over every returned row -> host ints (the host sync of a real decode loop)"""
        if self.xp == "mlx":
            a = self.mx.argmax(logits.reshape(-1, logits.shape[-1]), -1)
            return a.tolist()
        return logits.reshape(-1, logits.shape[-1]).argmax(-1).tolist()


def snapshot(states: dict, deep: bool) -> dict:
    """per-slot copy keeping the state's type (dict or object): deepcopy (in-place KV buffers) with a shallow copy.copy fallback; never dict(s)"""
    out = {}
    memo = {}                                              # one memo across slots: states sharing a cache (MlaDsaState layers) must share the copy too
    for k, s in states.items():
        if deep:
            try:
                out[k] = copy.deepcopy(s, memo)
                continue
            except Exception:
                pass
        out[k] = copy.copy(s)
    return out


def load_fake(kind, device, mx=None):
    from opprof.tiny import MlxPackedExperts, Stack, family
    if device == "mlx":
        g, w, meta = family(kind)
        from kyojin_core.backends.mlx import MLXBackend
        from kyojin_core.backends.mlx_mla import new_state
        conv = {}

        def wm(name):
            if name not in conv:
                t = w(name)
                t = t.t if isinstance(t, Stack) else t
                conv[name] = mx.array(t.numpy())
                if name.endswith("_down_exps.weight"):
                    pre = name[:-len("down_exps.weight")]
                    conv[name] = MlxPackedExperts(mx, wm(pre + "gate_exps.weight"), wm(pre + "up_exps.weight"), conv[name])
            return conv[name]
        return Model(g, MLXBackend(), wm, new_state, xp="mlx", device="mlx", name=f"tiny-{kind}", info=lambda n: meta.get(n), mx=mx)
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    dev = "cpu" if device == "cpu" else "cuda"
    g, w, meta = family(kind, device=dev)
    return Model(g, TorchRef(dev), w, new_state, xp="torch", device=dev, name=f"tiny-{kind}", info=lambda n: meta.get(n), kv_elt=4)


def _factory(spec):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def _graph_of(wire, config, names):
    """the pack config through kyojin add's wiring; models whose HF config nests text_config go through the flattened config (as the served graph_engine does)."""
    try:
        return wire.WiredCatalog(None, names=names).build(config)
    except Exception:                                   # noqa: BLE001
        from kyojin_core.graph.builders import build
        return build(dict(wire.flatten_config(config["raw"]), model_type=config["model_type"]))


def load_pack(a, mx=None):
    """generic wiring of kyojin add (add/source.read_config + add/wire): graph from the pack config + tensor names, WeightSource for the stored bytes.
    --loader pkg.mod:fn(pack, device, args) -> dict(graph, backend, weights, new_state[, info, name]) replaces it for anything else."""
    pack = os.path.expanduser(a.pack)
    name = a.model or os.path.basename(pack.rstrip("/"))
    if a.loader:
        d = _factory(a.loader)(pack, a.device, a)
        xp = "mlx" if a.device == "mlx" else "torch"
        return Model(d["graph"], d["backend"], d["weights"], d["new_state"], xp=xp, device="mlx" if xp == "mlx" else ("cpu" if a.device == "cpu" else "cuda"),
                     name=d.get("name", name), pack=pack, info=d.get("info"), mx=mx)
    from kyojin_core.add.source import detect_format, read_config
    from kyojin_core.add import wire
    from kyojin_core.graph.builders import build
    fmt = detect_format(pack)
    config = read_config(pack, fmt)
    ws = wire.open_ws(pack, config)
    names = set(ws.names())
    native = {}                     # GGUF: graph nodes name weights by their file name (blk.N.*), the source lists canonical names (as graph_engine)
    if config["format"] == "gguf":
        for n0 in names:
            nt = getattr(ws.get(n0), "native", None)
            if nt and nt not in names:
                native[nt] = n0

    def info(n):
        n = native.get(n, n)
        if n in ws:
            t = ws.get(n)
            return (t.fmt, int(t.nbytes), tuple(t.shape))
        return None
    if a.device in ("rocm", "cuda") and not a.src_config:
        # the served load itself (server/graph_engine.load_pack: profile env, registered loader / backend row / pick + weights), so the eager
        # executor runs the graph, backend and weights the server runs; a second wiring here missed served bindings (MLA absorbed k_b, GGUF file names)
        from kyojin_core.server import graph_engine
        p = graph_engine.load_pack(pack, "cuda", None)
        m = Model(p.graph, p.backend, p.weights, p.new_state, xp="torch", device="cuda", name=name, pack=pack, info=info, kv_elt=2)
        m.config = config
        return m
    # builders written against llama.cpp names test tensor presence with the FILE names (blk.N.*): give them both spellings, as graph_engine does
    # (canonical names alone take the builders' fallback branches: an MLA-MoE GGUF became q without lora + dense FFN layers)
    graph = build(json.load(open(os.path.expanduser(a.src_config)))) if a.src_config else _graph_of(wire, config, names | set(native))
    if a.device == "mlx":
        if not a.weights_factory:
            raise SystemExit("--device mlx with --pack needs --weights-factory pkg.mod:fn(pack, src_cfg, graph, mx) (same hook as mac_ceiling_profile.py)")
        from kyojin_core.backends.mlx import MLXBackend
        from kyojin_core.backends.mlx_mla import new_state
        w = _factory(a.weights_factory)(pack, config["raw"], graph, mx)
        return Model(graph, MLXBackend(), w, new_state, xp="mlx", device="mlx", name=name, pack=pack, info=info, mx=mx)
    kind = {"cpu": "torch_ref", "cuda": "cuda", "rocm": "rocm"}[a.device]
    dev = "cpu" if a.device == "cpu" else "cuda"
    be, ns, _ = wire.load_backend(kind, dev)
    if kind != "torch_ref":  # --src-config graphs only (the served load builds its own graph): dense tensors as torch, packed ones raw
        from kyojin_core.backends import torch_serve as _T
        w = _T.dense_or_raw(ws, dev, graph, be)
    else:
        w = wire.torch_weights(ws, dev)
    m = Model(graph, be, w, ns, xp="torch", device=dev, name=name, pack=pack, info=info, kv_elt=4 if kind == "torch_ref" else 2)
    m.config = config
    return m


def make_timer(m, a):
    if m.xp == "mlx":
        return TM.MlxTimer(m.mx)
    import torch
    hip = bool(getattr(torch.version, "hip", None))                       # a ROCm torch names its GPU "cuda": the runtime tells, not m.device
    if m.device != "cpu" and getattr(a, "timer", "auto") != "prof" and (a.timer == "sync" or hip):
        return TM.SyncTimer(torch)                                        # kineto returns no events on the ROCm stacks we have (0 kernels): synced per-node timing
    if m.device != "cpu":
        return TM.TorchProfTimer(m.g.nodes, os.path.join(os.path.expanduser(a.out), "traces"))
    return TM.CpuTimer()


# ---------------------------------------------------------------------------------------------------------------------------- served config & measurement
def launch_gaps_ms(wall_ms: float, device_ms: float) -> float:
    """GPU launch gaps = wall_ms - device_ms, clamped to [0, wall_ms] (never negative, never > wall_ms)."""
    w = max(0.0, float(wall_ms))
    d = max(0.0, float(device_ms))
    return min(w, max(0.0, w - d))


def served_prefill_chunk(m, ctx: int, ex=None) -> tuple[int, str]:
    """Return (chunk_rows, source) matching the server's default prefill chunk for this model/backend/ctx."""
    if m.xp == "mlx":
        from kyojin_core.server import mlx_engine as ME
        from kyojin_core.backends import mlx_memory
        from kyojin_core.server import mlx_meta
        _, chunk_of = ME.stepper_builder(getattr(m.g, "model_type", ""))
        ch = int(chunk_of(ctx))
        if os.environ.get("KYOJIN_MLX_CHUNK"):
            return ch, "env:KYOJIN_MLX_CHUNK"
        ced_pack = False
        acfg = mlx_memory._ced_attn_cfg(m.g)
        if acfg is not None:
            try:
                from kyojin_core.engine import ced as CED
                ced_pack = CED.plan(acfg) is not None
            except Exception:
                ced_pack = False
        if ced_pack and os.environ.get("KYOJIN_MLX_CED_CHUNK"):
            return int(os.environ["KYOJIN_MLX_CED_CHUNK"]), "env:KYOJIN_MLX_CED_CHUNK"
        src = "mlx_engine.stepper_builder"
        if ced_pack:
            ch, src = 8192, "mlx_engine.ced"
        if ch > 512 and m.mx is not None:
            try:
                free = mlx_memory.free_unified_bytes(m.mx)
                ram = mlx_memory._ram_bytes()
                active = int(m.mx.get_active_memory()) if hasattr(m.mx, "get_active_memory") else 0
                heavy = ram > 0 and active > ME.HEAVY_WEIGHTS_FRAC * ram
                fit = mlx_meta.budget_chunk(ch, free, row_bytes=ME.HEAVY_ROW_BYTES if heavy else ME.CHUNK_ROW_BYTES)
                if fit != ch:
                    return fit, f"mlx_engine.budget_chunk({ch}->{fit})"
            except Exception:
                pass
        return ch, src
    from kyojin_core.spec import graph_spec as GS
    ch = int(GS._default_prefill_chunk(m.be, prompt_len=ctx))
    big = int(GS.prefill_big_chunk(ch, int(ctx), be=m.be, ex=ex))
    if big != ch:
        return big, f"graph_spec.prefill_big_chunk({ch}->{big})"
    return ch, "graph_spec._default_prefill_chunk"


def served_graph_mode(m, ex, goal: str, rows: int, override: str = "auto") -> tuple[bool, str]:
    """Return (use_graph, reason) matching the server's graph / compiled decode mode for (goal, rows)."""
    if goal == "prefill":
        return False, "prefill_eager"
    if override == "off":
        return False, "cli:off"
    if m.xp == "mlx":
        if override == "on":
            return True, "cli:on(mlx)"
        from kyojin_core.server import mlx_engine as ME
        from kyojin_core.backends import mlx_memory
        from kyojin_core.server import mlx_meta
        fixed = mlx_meta._all_states_fixed(m.g)
        host_reads = mlx_meta._host_row_reads(m.g, m.w) if hasattr(m.w, "cache") else False
        use = bool(fixed and not host_reads and rows <= 8)
        return use, f"mlx:fixed_states={fixed},host_reads={host_reads}"
    from kyojin_core.backends import caps
    from kyojin_core.spec import graph_spec as GS
    c = caps.current(m.torch)
    if override == "on":
        return True, f"cli:on({c.kind})"
    gm = GS._graph_mode(ex, None)
    if gm and rows > 1 and not getattr(m.be, "capture_safe_multi", lambda: True)():
        return False, f"caps:{c.kind}:capture_safe_multi=False"
    return gm, f"caps:{c.kind}:capture_safe={gm}"


def _copy_in_place(dst, src, torch_mod):
    """Restore `dst` state values from `src` without replacing tensor buffers (keeps addresses fixed for CUDA graphs)."""
    if isinstance(dst, dict) and isinstance(src, dict):
        for k, v in src.items():
            dv = dst.get(k)
            if dv is not None and torch_mod.is_tensor(dv) and torch_mod.is_tensor(v) and dv.shape == v.shape and dv.dtype == v.dtype:
                dv.copy_(v)
            elif isinstance(dv, dict) and isinstance(v, dict):
                _copy_in_place(dv, v, torch_mod)
            else:
                dst[k] = v
    elif hasattr(dst, "__dict__") and hasattr(src, "__dict__"):
        _copy_in_place(dst.__dict__, src.__dict__, torch_mod)


def _rewind_in_place(state, base_snap, s0, rows, torch_mod):
    from kyojin_core.spec.state_iface import rewind_states
    if rewind_states(state, s0, 0, rows=rows):
        return
    for k, sv in base_snap.items():
        if k in state:
            _copy_in_place(state[k], sv, torch_mod)


def parse_modes(s):
    out = []
    for x in s.split(","):
        x = x.strip()
        if not x:
            continue
        if x in ("decode", "decode_t1"):
            out.append(("decode_t1", 1))
        elif x.startswith("rows:"):
            out.append(("decode_rows", int(x[5:])))
        elif x in ("prefill", "prefill:auto"):
            out.append(("prefill", None))
        elif x.startswith("prefill:"):
            out.append(("prefill", cp.parse_list(x[8:])[0]))
        else:
            raise SystemExit(f"bad mode {x!r} (decode | rows:R | prefill[:CHUNK|auto])")
    return out


def _vocab(g):
    return next((int(n.params.get("vocab", 0)) for n in g.nodes if n.block == "lm_head"), 0) or int(g.config.get("vocab_size", 0) or 32)


def _eq(m, a, singles):
    """True / False if the R-row value equals the concatenated single-row values bitwise, None if not comparable"""
    try:
        if m.xp == "torch":
            t = m.torch
            if not (t.is_tensor(a) and a.dim() and all(t.is_tensor(s) and s.dim() and s.shape[0] == 1 for s in singles) and a.shape[0] == len(singles)):
                return None
            b = t.cat(list(singles), 0)
            return bool(a.shape == b.shape and a.dtype == b.dtype and t.equal(a, b))
        mx = m.mx
        if not (isinstance(a, mx.array) and a.ndim and a.shape[0] == len(singles) and all(isinstance(s, mx.array) and s.ndim and s.shape[0] == 1 for s in singles)):
            return None
        b = mx.concatenate(list(singles), 0)
        return bool(a.shape == b.shape and a.dtype == b.dtype and mx.array_equal(a, b).item())
    except Exception:
        return None


def exact_rows(m, ex, base, toks, ctx):
    """node id -> True (exact) / False (this node breaks row/T=1 equality although its inputs agree) / None (unknown or inputs already differ)"""
    def capture(state, ids, pos, head):
        cap = {}

        def hook(n, vals):
            for o in n.outs:
                if o in vals:
                    v = vals[o]
                    cap[o] = v.clone() if m.xp == "torch" and m.torch.is_tensor(v) else v
        ex.state, ex.hook = state, hook
        try:
            ex.run(tokens=m.ids(ids), pos=m.ids(pos), head_rows=head)
        finally:
            ex.hook = None
        return cap
    R = len(toks)
    rows = capture(snapshot(base, m.deep), toks, range(ctx, ctx + R), "all")
    st = snapshot(base, m.deep)
    singles = [capture(st, [toks[i]], [ctx + i], "all") for i in range(R)]
    eq = {}
    for v, a in rows.items():
        s = [x.get(v) for x in singles]
        eq[v] = None if any(x is None for x in s) else _eq(m, a, s)
    out = {}
    for n in m.g.nodes:
        ins = [eq.get(v, True) if v not in m.g.inputs else True for v in n.ins]
        if not all(x is True for x in ins):
            out[n.id] = None
            continue
        o = [eq.get(v) for v in n.outs]
        out[n.id] = False if any(x is False for x in o) else (True if all(x is True for x in o) else None)
    return out


def _combine(vs):
    vs = list(vs)
    if any(v is False for v in vs):
        return False
    return True if any(v is True for v in vs) else None


def profile_ctx(m, a, ctx, modes, calib, common):
    """-> list of schema-v1 profiles (one per mode) at this ctx"""
    from kyojin_core.graph.exec import Executor
    from kyojin_core.spec.state_iface import head_last_row, verify_pass
    import random
    rng = random.Random(a.seed + ctx)
    V = _vocab(m.g)
    ex = Executor(m.g, m.be, m.w, m.new_state)
    srv_chunk, srv_chunk_src = served_prefill_chunk(m, ctx, ex)
    fill_chunk = int(getattr(a, "chunk", 0) or 0) or srv_chunk
    graph_opt = getattr(a, "graph", "auto")
    log(f"{m.name} ctx {ctx}: served config prefill_chunk={srv_chunk} ({srv_chunk_src}), fill_chunk={fill_chunk}, graph={graph_opt}, head_last=True")
    t0 = time.perf_counter()
    with head_last_row():
        for s in range(0, ctx, fill_chunk):                                # fill the KV to ctx (not timed)
            n = min(fill_chunk, ctx - s)
            ex.run(tokens=m.ids([rng.randrange(V) for _ in range(n)]), pos=m.ids(range(s, s + n)), head_rows="last")
    m.sync()
    if m.xp == "torch" and m.device != "cpu":
        import gc, torch
        gc.collect(); torch.cuda.empty_cache()                            # return the fill chunks' workspace before the snapshots (unified memory is tight)
    log(f"{m.name} ctx {ctx}: filled in {time.perf_counter() - t0:.1f}s")
    base = snapshot(ex.state, m.deep)
    cls = C.classify(m.g)
    serves = cp.classify_graph(m.g)
    topk = C.top_k_of(m.g)
    out = []
    for goal, T_req in modes:
        if goal == "prefill" and not T_req:
            T, chunk_src = srv_chunk, srv_chunk_src
        else:
            T, chunk_src = int(T_req), ("cli:--modes" if goal == "prefill" else None)
        head = "all" if goal == "decode_rows" else "last"
        head_ctx = head_last_row if head == "last" else contextlib.nullcontext
        use_graph, graph_reason = served_graph_mode(m, ex, goal, T, graph_opt)
        toks = [rng.randrange(V) for _ in range(T)]
        tids, pids = m.ids(toks), m.ids(range(ctx, ctx + T))

        def one(hook=None, timer=None):
            ex.state = snapshot(base, m.deep)
            m.sync()
            ex.hook = hook
            t = time.perf_counter()
            try:
                with head_ctx():
                    lg = ex.run(tokens=tids, pos=pids, head_rows=head)["logits"]
                if timer is not None:
                    with timer.region("sampler"):
                        m.sample(lg); m.sync()
                else:
                    m.sample(lg); m.sync()
            finally:
                ex.hook = None
            return time.perf_counter() - t

        graph_captured = False
        wall = None
        if use_graph and m.xp == "torch":
            try:
                from kyojin_core.backends.cuda.graph_decode import GraphDecode
                from kyojin_core.spec.state_iface import arm_states, snapshot_states
                ex.state = snapshot(base, m.deep)
                if goal == "decode_rows":
                    arm_states(ex.state, T)
                gbase = snapshot(ex.state, m.deep)
                s0 = snapshot_states(ex.state)
                gd = GraphDecode(ex, rows=T, wrap=verify_pass if goal == "decode_rows" else head_last_row)

                def one_graph():
                    _rewind_in_place(ex.state, gbase, s0, T, m.torch)
                    m.sync()
                    t = time.perf_counter()
                    if T == 1:
                        lg = gd.step(toks[0], ctx)
                    else:
                        gout = gd.run(toks, ctx)
                        lg = gout["logits"] if isinstance(gout, dict) else gout
                    m.sample(lg); m.sync()
                    return time.perf_counter() - t
                for _ in range(max(a.warm, 3)):
                    one_graph()
                wall = statistics.median([one_graph() for _ in range(a.reps)])
                graph_captured = bool(gd.n_capture > 0)
            except Exception as e:                                        # noqa: BLE001
                log(f"  {goal} R={T}: graph mode fallback to eager ({type(e).__name__}: {e})")
                wall = None
        if wall is None:
            for _ in range(a.warm):
                one()
            wall = statistics.median([one() for _ in range(a.reps)])
        timer = make_timer(m, a)
        runs, timed = [], []
        for _ in range(a.prof_reps):
            timer.start()
            timed.append(one(timer.hook, timer))
            runs.append(timer.stop())
        med = lambda key, k: statistics.median([r[key].get(k, 0.0) or 0.0 for r in runs])     # noqa: E731
        ex_rows = exact_rows(m, ex, base, toks, ctx) if goal == "decode_rows" and not a.no_exact else {}
        head_rows = 1 if head == "last" else T
        agg = collections.OrderedDict()
        tot_b = tot_f = 0.0
        node_sum = 0.0
        for n in m.g.nodes:
            winfo = {r: m.info(nm) for r, nm in n.weights.items()}
            fmt = next((i[0] for r, i in winfo.items() if i is not None and r in ("weight", "gate", "gate_up", "down")), None) or \
                next((i[0] for i in winfo.values() if i is not None), None)
            by, fl = C.node_cost(n, T, ctx, winfo, topk.get(n.id, 0), head_rows=head_rows, kv_elt=m.kv_elt)
            ms = 1e3 * med("node_s", n.id)
            node_sum += ms
            key = (cls[n.id], C.label(n, fmt, serves.get(n.id)))
            d = agg.setdefault(key, {"class": key[0], "node": key[1], "ms": 0.0, "count": 0, "bytes": 0.0, "flops": 0.0, "_exact": []})
            d["ms"] += ms
            k = runs[0].get("node_kernels")
            d["count"] += int(statistics.median([(r["node_kernels"] or {}).get(n.id, 0) for r in runs])) if k is not None else int(runs[0]["node_calls"].get(n.id, 0))
            d["bytes"] += by
            d["flops"] += fl
            d["_exact"].append(ex_rows.get(n.id))
            tot_b += by
            tot_f += fl
        ops = []
        for d in agg.values():
            d["exact_rows"] = _combine(d.pop("_exact")) if goal == "decode_rows" and not a.no_exact else None
            d["bytes"], d["flops"] = int(round(d["bytes"])), int(round(d["flops"]))
            d["extra_bytes"] = None
            ops.append(d)
        samp = 1e3 * med("region_s", "sampler")
        ops.append({"class": "lm_head", "node": "sampler", "ms": samp, "count": 1, "bytes": int(head_rows * V * 4), "flops": 0, "extra_bytes": None, "exact_rows": None})
        r0 = runs[0]
        gpu = r0.get("device_ms") is not None
        scaled = None
        wall_ms = 1e3 * wall
        device_ms = idle = 0.0
        trace_idle = None
        if gpu:
            un = 1e3 * med("node_s", "__unmapped__")
            if un:
                ops.append({"class": "glue", "node": "kernels outside node ranges", "ms": un, "count": int(r0["node_kernels"].get("__unmapped__", 0)),
                            "bytes": 0, "flops": 0, "extra_bytes": None, "exact_rows": None})
            device_ms = statistics.median([r["device_ms"] for r in runs])
            trace_idle = statistics.median([r["gpu_idle_ms"] for r in runs])
            idle = launch_gaps_ms(wall_ms, device_ms)
            ops.append({"class": "launch_gaps", "node": "gpu idle between kernels", "ms": idle, "count": None, "bytes": 0, "flops": 0, "extra_bytes": None, "exact_rows": None})
            ops.append({"class": "host_syncs", "node": "sync / blocking copy calls", "ms": statistics.median([r["host_sync_ms"] for r in runs]),
                        "count": int(statistics.median([r["host_sync_count"] for r in runs])), "bytes": 0, "flops": 0, "extra_bytes": None, "exact_rows": None})
        else:
            over = 1e3 * statistics.median(timed) - node_sum - samp
            if "sync_overhead_s" in r0 and node_sum + samp > wall_ms and node_sum > 0:
                # synced nodes still over-count (an empty node costs less than the real per-node pipeline drain): scale node ms so sum == wall
                f = max(0.0, wall_ms - samp) / node_sum
                for o_ in ops:
                    if o_["node"] != "sampler":
                        o_["ms"] *= f
                scaled = {"factor": f, "unscaled_sum_ms": node_sum + samp}
                over = 0.0
            ops.append({"class": "glue", "node": "executor between nodes", "ms": max(0.0, over), "count": None, "bytes": 0, "flops": 0, "extra_bytes": None,
                        "exact_rows": None})
        bw, pk = calib.get("bandwidth_gbs"), calib.get("flops_peak_tflops")
        floor = (tot_f / (pk * 1e12) * 1e3 if pk else None) if goal == "prefill" else (tot_b / (bw * 1e9) * 1e3 if bw else None)
        p = dict(common)
        p.update({"ctx": ctx, "goal": goal, "rows_per_pass": T, "wall_ms": wall_ms, "sync_overhead_us": (1e6 * runs[0]["sync_overhead_s"]) if "sync_overhead_s" in runs[0] else None, "scaled_to_wall": scaled, "sync_raw_sum_ms": (1e3 * statistics.median([r["sync_raw_node_s"] for r in runs])) if "sync_raw_node_s" in runs[0] else None, "bandwidth_gbs": bw, "flops_peak_tflops": pk, "ops": ops})
        p["served_config"] = {
            "prefill_chunk": T if goal == "prefill" else srv_chunk,
            "prefill_chunk_source": chunk_src or srv_chunk_src,
            "fill_chunk": fill_chunk,
            "graph_mode": use_graph,
            "graph_mode_reason": graph_reason,
            "graph_captured": graph_captured,
            "head_last": head == "last",
            "head_rows": head_rows,
        }
        if gpu:
            p["device_ms"] = device_ms
            p["gpu_idle_ms"] = idle
            p["host_sync_count"] = int(statistics.median([r["host_sync_count"] for r in runs]))
            p["kernels"] = r0["kernels"]
        p["timer"] = {"kind": timer.kind, "reps": a.reps, "prof_reps": a.prof_reps, "timed_pass_ms": 1e3 * statistics.median(timed),
                      "fence_floor_us": 1e6 * getattr(timer, "floor_s", 0.0)}
        if trace_idle is not None:
            p["timer"]["trace_gpu_idle_ms"] = trace_idle
        p["totals"] = {"bytes": int(tot_b), "flops": int(tot_f), "floor_ms": floor, "lost_ms": None if floor is None else wall_ms - floor}
        out.append(p)
        log(f"  {goal} R={T} (graph={use_graph}/{graph_captured}, head_last={head == 'last'}): wall {wall_ms:.3f} ms, floor {floor if floor is None else round(floor, 4)} ms")
    return out


# ---------------------------------------------------------------------------------------------------------------------------- main
def git_sha():
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or "?"
    except Exception:
        return "?"


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-") or "x"


def fname(p):
    g = p["goal"] + (f"_r{p['rows_per_pass']}" if p["goal"] == "decode_rows" else f"_c{p['rows_per_pass']}" if p["goal"] == "prefill" else "")
    return f"{safe(p['machine'])}_{safe(p['model'])}_{g}_ctx{p['ctx']}.json"


def render(md, files, owners=None):
    import optable_gen
    os.makedirs(os.path.dirname(os.path.abspath(md)), exist_ok=True)
    return optable_gen.main(list(files) + ["-o", md] + (["--owners", owners] if owners and os.path.exists(owners) else []))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pack")
    src.add_argument("--fake-tiny", choices=("dense", "moe"), help="synthetic tiny family, no pack (tests, doc example)")
    ap.add_argument("--device", choices=("cpu", "cuda", "rocm", "mlx"), default="cpu")
    ap.add_argument("--modes", default="decode,rows:4,rows:8,prefill", help="comma list: decode | rows:R | prefill[:CHUNK|auto] (default prefill = served chunk)")
    ap.add_argument("--ctx", default="2048")
    ap.add_argument("--machine", required=True, help="chip name of the table (strix, mac, rtx)")
    ap.add_argument("--model", default=None, help="model name in the table (default: pack dir name / tiny-<family>)")
    ap.add_argument("--out", default="~/work/optable/json", help="directory for the per (goal, ctx) JSON files")
    ap.add_argument("--md", default=None, help="table path (default ~/work/optable/<machine>_<model>.md); 'none' = no table")
    ap.add_argument("--owners", default="~/work/optable/owners.json", help="owner column {class: owner} for optable_gen (skipped when absent)")
    ap.add_argument("--bw-gbs", type=float, default=0.0)
    ap.add_argument("--tflops", type=float, default=0.0)
    ap.add_argument("--no-calibrate", action="store_true", help="no probe: floors stay unknown unless --bw-gbs / --tflops")
    ap.add_argument("--calib-mib", type=int, default=0, help="read-sum size of the bandwidth probe (torch devices; 0 = 2 GiB GPU / 256 MiB CPU)")
    ap.add_argument("--reps", type=int, default=5, help="unprofiled passes per goal (median = wall_ms)")
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--prof-reps", type=int, default=3, help="timed (hooked) passes per goal, median per node")
    ap.add_argument("--chunk", type=int, default=0, help="prefill chunk used to fill the KV to ctx (0 = served prefill chunk)")
    ap.add_argument("--graph", choices=("auto", "on", "off"), default="auto", help="decode graph mode: auto = match server (caps / MLX compile), on = force, off = eager")
    ap.add_argument("--no-exact", action="store_true", help="skip the exact-rows check of the decode_rows goals")
    ap.add_argument("--loader", default=None, help="pkg.mod:fn(pack, device, args) -> dict(graph, backend, weights, new_state[, info, name])")
    ap.add_argument("--weights-factory", default=None, help="mlx + --pack: pkg.mod:fn(pack, src_cfg, graph, mx) -> callable name -> tensor")
    ap.add_argument("--src-config", default=None, help="graph builder config (default: the pack config through kyojin add's wiring)")
    ap.add_argument("--mlx-cpu", action="store_true", help="mlx on its CPU device (tests; the Metal timer path without the GPU)")
    ap.add_argument("--timer", choices=("auto", "prof", "sync"), default="auto", help="torch GPU timer: prof = torch.profiler (kernel counts, gaps), sync = synchronize per node (auto: sync on rocm)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    modes, ctxs = parse_modes(a.modes), cp.parse_list(a.ctx)

    mx = None
    if a.device == "mlx":
        import mlx.core as mx
        if a.mlx_cpu:
            mx.set_default_device(mx.cpu)
    m = load_fake(a.fake_tiny, a.device, mx) if a.fake_tiny else load_pack(a, mx)
    if a.model:
        m.name = a.model

    calib = {"bandwidth_gbs": a.bw_gbs or None, "flops_peak_tflops": a.tflops or None, "overridden": [k for k, v in (("bandwidth_gbs", a.bw_gbs), ("flops_peak_tflops", a.tflops)) if v]}
    if not a.no_calibrate and not (a.bw_gbs and a.tflops):
        from opprof import calib as CB
        meas = CB.mlx_calibrate(mx) if a.device == "mlx" else CB.torch_calibrate(m.device, mib=a.calib_mib, mm=1024 if a.calib_mib else 0)
        calib["measured"] = meas
        if m.xp == "torch" and m.device != "cpu":
            import gc, torch
            gc.collect(); torch.cuda.empty_cache()                        # the probe buffers (2 GiB + matmul) must not sit in the allocator beside a 114 GB model
        calib["bandwidth_gbs"] = calib["bandwidth_gbs"] or meas["bandwidth_gbs"]
        calib["flops_peak_tflops"] = calib["flops_peak_tflops"] or meas["flops_peak_tflops"]
        log(f"calibration: {meas['bandwidth_gbs']:.1f} GB/s, {meas['flops_peak_tflops']:.2f} TFLOPS ({meas['method']})")

    sha = git_sha()
    common = {"schema": 1, "machine": a.machine, "backend": BACKEND_NAME[a.device], "model": m.name, "date": datetime.date.today().isoformat(),
              "tool": f"op_profile@{sha}", "sha": sha, "calibration": calib, "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KYOJIN_") and not _SECRET.search(k)},
              "graph": {"model_type": m.g.model_type, "nodes": len(m.g.nodes), "attention": cp.attention_variants(m.g), "classes": dict(collections.Counter(C.classify(m.g).values()))}}
    if m.pack:
        common["pack"] = m.pack
        try:
            idx = cp.shard_index(m.pack)
            if idx:
                bm = cp.byte_model({k: v[0] for k, v in idx.items()}, cp_cfg(m), m.g, {k: v[1] for k, v in idx.items()})
                common["pack_bytes"] = {"active_bytes_per_token": bm["active_bytes_per_token"], "pack_bytes": bm["pack_bytes"]}
        except Exception as e:
            common["pack_bytes"] = {"error": repr(e)[:200]}

    out_dir = os.path.expanduser(a.out)
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for ctx in ctxs:
        for p in profile_ctx(m, a, ctx, modes, calib, common):
            path = os.path.join(out_dir, fname(p))
            with open(path, "w") as f:
                json.dump(p, f, indent=1)
            written.append(path)
            print(path)
    md = a.md or os.path.join(os.path.expanduser("~/work/optable"), f"{safe(a.machine)}_{safe(m.name)}.md")
    if md != "none":
        files = sorted(set(glob.glob(os.path.join(out_dir, f"{safe(a.machine)}_{safe(m.name)}_*.json"))) | set(written))
        render(os.path.expanduser(md), files, os.path.expanduser(a.owners))
        print(os.path.expanduser(md))
    return written


def cp_cfg(m):
    raw = dict(getattr(m, "config", {}).get("raw", {}) if getattr(m, "config", None) else m.g.config)
    try:
        from kyojin_core.add.wire import flatten_config
        raw = flatten_config(raw)
    except Exception:
        pass
    return raw


if __name__ == "__main__":
    main()
