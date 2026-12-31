"""Engine adapters for tools/quality_gate.py: one factory per core backend, all returning an object with
    tokenize(text) -> list[int]      and      logits(ids) -> float32 numpy [len(ids), V]   (every position, teacher forced)
Pass them as  --adapter quality_gate_adapters:<factory> --arg "k=v k=v"   (run from the tools/ directory or with it on PYTHONPATH).

  generic      checkpoint folder through `kyojin add` wiring (config + weights + B1 graph): any model the add pipeline knows.
               arg: path=<model dir> backend=cuda|rocm|torch_ref device=cuda [tok=<tokenizer.json>]            (Qwen on CUDA: backend=cuda)
  rocm_graph   exl3 / quantised pack through the core graph + TorchRocmBackend (Strix HIP or any torch device); the model comes from the pack's config.json model_type (PACK_LOADERS). Old name: ernie_rocm.
               arg: pack=<pack dir> tok=<tokenizer.json> [cfg=<config.json, default <pack>/config.json>] [device=cuda] [dtype=f32|bf16] [chunk=512]
  mlx_graph    exl3 / quantised pack on Metal (model from config.json model_type) (Stepper, rows="all" chunks, as tools/mac_verify_kl.py).
               arg: pack=<pack dir> cfg=<config.json> tok=<tokenizer.json> [chunk=64] [exact=1] [cap=<MLA capacity, default 4096+64; raise it with --ctx-long>]
               needs KYOJIN_MLX_PATH=<kyojin_mlx with exl3 kernels> as tools/mac_verify_kl.py
  mlx_pkg      checkpoint dir (checkpoint names, any size, e.g. a tiny test model; model from config model_type, PKG_MODELS) through the kyojin_mlx package Model, chunked with a cache.
               arg: dir=<model dir> tok=<tokenizer.json> [chunk=64]   (Metal; mx.cpu when the caller sets it)
  cuda         any pack of the CUDA core backend whose arch the decensor adapters know (Qwen3.5/3.8 EXL3 today; arch read from <pack>/config.json), on the
               whole-step CUDA graph decode path, teacher forced token by token (position 0 by prefill, every other position by a decode step).
               arg: pack=<pack dir> mode=plain|spec|batch [tok=<tokenizer.json, default <pack>/tokenizer.json>] [kv=fp16|tq6] [topk=2048]
                 plain  T=1 GraphDecode (the reference path)
                 spec   M-row verify graph (armed GDN history) with a random keep k in 1..M per pass + in-place rewind, as tools/qwen_spec_gate.py  [depth=3, seed=0]
                 batch  the prompt is session 0 of `rows` sessions (default 8; the others replay rolled copies of it) through SessionPool.decode_batch (BatchGraphDecode)
               Use `quality_gate.py make-ref --ctx-long 8192` for an 8K long case. The long prompt would be 8K x 248K x 4 B = 8 GB of logits: past 256 MB the adapter
               keeps the top-`topk` logits + the exact log-sum-exp per position (LazyTopK) and rebuilds the rest as a flat tail with the exact mass.
  from_runner  wrap an already built GraphRunner / RunnerCheck (python use, tests).

Positions are run in chunks that continue the same cache, so a 4k-token long prompt needs no more memory than a chunk."""
import json, os, sys
import numpy as np


# model_type (prefix of the config.json value) -> how to load that family. A new family = one row here, no new adapter.
PACK_LOADERS = {   # exl3 / quantised packs through core Executor weights: (module, class, kwargs-by-backend)
    "ernie5_5": ("kyojin_core.weights.hc_hybrid_exl3", "HcHybridExl3Weights"),
}
PKG_MODELS = {     # checkpoint dirs through a kyojin_mlx package model: (module, Model, ModelConfig)
    "ernie5_5": ("kyojin_mlx.ernie5_5", "Model", "ModelConfig"),
}


def _by_type(table, cfg, what):
    mt = str(cfg.get("model_type", ""))
    for k, v in table.items():
        if mt.startswith(k): return v
    raise ValueError("%s: no loader registered for model_type %r (known: %s); add a row to the table or use the `generic` adapter" % (what, mt, sorted(table)))


def parse_arg(s):
    d = {}
    for part in (s or "").replace(",", " ").split():
        k, _, v = part.partition("="); d[k] = v
    return d


def _tokenizer(path):
    if not path:
        def no_tok(s): raise RuntimeError("no tok=<tokenizer.json> given: use --rows-only / stored rows, or pass tok=")
        return no_tok
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(path)
    return lambda s: list(t.encode(s, add_special_tokens=False).ids)


class RunnerAdapter:
    """GraphRunner (kyojin_core.add.wire) -> gate adapter. Chunked teacher-forced logits over one cache.
    The executor is called here with head_rows="all": GraphRunner._run leaves the default ("last") and a graph with a row_select node
    (ERNIE, DeepSeek-V4) would then return ONE row per chunk. max_ctx: attention buffers are sized for the prompt (+64) as the session pool does."""

    def __init__(self, runner, tokenize, chunk=512, set_max_ctx=False):
        self.r, self.tokenize, self.chunk, self.set_max_ctx = runner, tokenize, int(chunk), set_max_ctx

    def _run(self, cache, ids):
        r = self.r
        r.ex.state = cache.states
        out = r.ex.run(tokens=r.to_dev(list(ids)), pos=r.to_dev(list(range(cache.pos, cache.pos + len(ids)))), head_rows="all")["logits"]
        cache.pos += len(ids)
        out = np.asarray(r.to_np(out), dtype=np.float32)
        if out.size % len(ids):
            raise RuntimeError("logits of %d values for %d positions" % (out.size, len(ids)))
        return out.reshape(len(ids), -1)

    def logits(self, ids):
        ids = list(ids)
        if not ids: raise ValueError("empty prompt")
        if getattr(self, "topk", 0) and len(ids) * 4 * self._vocab() > (2 << 30): return self._logits_topk(ids)
        c = self.r.make_cache()
        if self.set_max_ctx:
            for st in c.states.values():
                if isinstance(st, dict): st["max_ctx"] = len(ids) + 64
        out = None
        try:
            import torch; guard = torch.no_grad()
        except ImportError:
            import contextlib; guard = contextlib.nullcontext()
        with guard:
            for a in range(0, len(ids), self.chunk):
                part = self._run(c, ids[a:a + self.chunk])
                if out is None: out = np.empty((len(ids), part.shape[1]), np.float32)     # one [N, V] buffer, no list + concatenate copy
                if part.shape[1] != out.shape[1]: raise RuntimeError("vocab changed between chunks")
                out[a:a + len(part)] = part
        return out


def _vocab(self):
    if getattr(self, "_V", None) is None:
        c = self.r.make_cache(); self._V = self._run(c, [0]).shape[1]
    return self._V


def _logits_topk(self, ids):
    """long prompts: keep per-position top-K + exact logsumexp + the exact target log-prob (LazyTopK), never the dense [T, V]."""
    import torch
    c = self.r.make_cache(); vals, idxs, lses, tgt = [], [], [], []
    for a in range(0, len(ids), self.chunk):
        part = torch.as_tensor(self._run(c, ids[a:a + self.chunk]))
        v, i = part.topk(self.topk, -1); l = torch.logsumexp(part.double(), -1)
        vals.append(v.numpy()); idxs.append(i.int().numpy()); lses.append(l.float().numpy())
        for k in range(part.shape[0]):
            if a + k + 1 < len(ids): tgt.append(float(part[k, ids[a + k + 1]].double() - l[k]))
    out = LazyTopK(np.concatenate(vals), np.concatenate(idxs), np.concatenate(lses), self._V)
    out.tgt = np.asarray(tgt, dtype=np.float64)
    return out


RunnerAdapter._vocab, RunnerAdapter._logits_topk = _vocab, _logits_topk


_PORTABLE_GLUE_OPS = ("try_portable_rope_heads", "try_portable_rmsnorm", "try_portable_hc_residual", "try_portable_tok_topk")


def _dither_embed(be):
    """Wrap be.embed so each output element moves by +1 fp16 ULP (torch.nextafter toward +inf), added in the output's own dtype: a reproducible dithered twin of the same pack."""
    import torch
    inner = be.embed

    def embed(*a, **k):
        y = inner(*a, **k)
        if not torch.is_tensor(y): return y
        y16 = y.to(torch.float16)
        return y + (torch.nextafter(y16, torch.full_like(y16, float("inf"))) - y16).to(y.dtype)
    be.embed = embed
    return be


def _disable_portable_glue():
    from kyojin_core.ext import portable_glue as _pg
    for fn_name in _PORTABLE_GLUE_OPS:
        if hasattr(_pg, fn_name):
            setattr(_pg, fn_name, lambda *_, **__: None)


def _flag(v):
    return str(v).lower() in ("1", "true", "yes")


def served_pack(arg):
    """the pack exactly as `python -m kyojin_core.server` loads it (graph_engine.load_pack: backend, profile env, flags from the environment), teacher forced over one cache.
    arg: path=<pack dir> [device=cuda] [chunk=512] [topk=2048] [ref=0|1] [dither=1ulp]
    ref=1 disables the 4 portable GPU glue ops (rope_heads, rmsnorm, hc_residual, tok_topk) on the same pack backend, so those ops take the backend's
    own path; the weights, graph and backend are unchanged, so this is NOT a pure TorchRef run and NOT an independent reference.
    dither=1ulp perturbs the embedding output by +1 ULP in fp16 (torch.nextafter), giving the dithered twin used for the sensitivity floor."""
    import torch
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.add.wire import GraphRunner
    a = parse_arg(arg); dev = a.get("device", "cuda")
    pk = load_pack(a["path"], dev)
    be = pk.backend
    if _flag(a.get("ref", "0")): _disable_portable_glue()
    dither = str(a.get("dither", "")).lower()
    if dither not in ("", "0", "off", "1ulp"): raise ValueError("dither must be 1ulp (or unset), got %r" % dither)
    if dither == "1ulp": _dither_embed(be)
    r = GraphRunner(pk.graph, be, pk.weights, pk.new_state, lambda ids: torch.tensor(ids, dtype=torch.long, device=dev))
    ad = RunnerAdapter(r, lambda s: list(pk.tokenizer.encode(s)), a.get("chunk", 512), set_max_ctx=True)
    ad.topk = int(a.get("topk", 2048))
    return ad


def from_runner(runner, tokenize, chunk=512, set_max_ctx=False):
    return RunnerAdapter(runner, tokenize, chunk, set_max_ctx)


def generic(arg):
    from kyojin_core.add import source, wire
    a = parse_arg(arg)
    path = a["path"]; backend = a.get("backend", "cuda"); device = a.get("device", "cuda" if backend != "torch_ref" else "cpu")
    fmt = source.detect_format(path); config = source.read_config(path, fmt)
    graph = wire.WiredCatalog(device=backend).build(config)
    tok = _tokenizer(a.get("tok")) if a.get("tok") else None
    hooks = wire.make_hooks(device=device, backend=backend, tokenizer=None)
    chk = hooks["model_factory"](graph, path, config)       # RunnerCheck over a GraphRunner
    return RunnerAdapter(chk.r, tok or chk.tokenize, a.get("chunk", 512))


def rocm_graph(arg):
    import torch
    from kyojin_core.backends.torch_ref import new_state
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.add.wire import GraphRunner
    from kyojin_core.graph.builders import build
    import importlib
    a = parse_arg(arg); dev = a.get("device", "cuda"); dt = a.get("dtype", "f32")
    if dt not in ("f32", "bf16"): raise ValueError("dtype must be f32 or bf16 (exl3 pack loader), got %r" % dt)
    cfg = json.load(open(a.get("cfg") or a["pack"].rstrip("/") + "/config.json"))
    g = build(cfg)
    mod, cls = _by_type(PACK_LOADERS, cfg, "rocm_graph")
    W = getattr(importlib.import_module(mod), cls)(a["pack"], cfg=cfg, dtype=dt, device=dev, linear="k1")
    B = TorchRocmBackend(dev)
    r = GraphRunner(g, B, W, getattr(B, "new_state", new_state), lambda ids: torch.tensor(ids, dtype=torch.long, device=dev))
    return RunnerAdapter(r, _tokenizer(a.get("tok")), a.get("chunk", 512), set_max_ctx=True)


class MlxStepperAdapter:
    def __init__(self, st, tokenize, chunk=64, cap=None):
        self.st, self.tokenize, self.chunk, self.cap = st, tokenize, int(chunk), cap

    def logits(self, ids):
        import mlx.core as mx
        st = self.st
        if not len(ids): raise ValueError("empty prompt")
        if self.cap is not None and len(ids) > self.cap:     # FixedMlaKV buffers have a fixed capacity: slice_update past it would be silently wrong
            raise ValueError("prompt of %d tokens > MLA capacity %d: pass cap=<tokens + 64>" % (len(ids), self.cap))
        for s in st.ex.state.values():                       # back to the empty state of a fresh Executor
            if isinstance(s, dict): s.clear()
        st.n = 0
        ids = list(ids); rows = [st.prefill(ids[:1])[-1:]]; mx.eval(rows[0])
        for a in range(1, len(ids), self.chunk):
            out = st.step(ids[a:a + self.chunk], rows="all"); mx.eval(out); rows.append(out)
        return np.asarray(mx.concatenate(rows, 0).astype(mx.float32), dtype=np.float32)


def mlx_graph(arg):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.exec import Executor
    import importlib
    a = parse_arg(arg)
    if a.get("exact") in ("1", "true"):
        from kyojin_core.backends.mlx_exact_rows import apply as apply_exact
        apply_exact()
    cfg = json.load(open(a["cfg"])); g = build(cfg)
    mod, cls = _by_type(PACK_LOADERS, cfg, "mlx_graph")
    W = getattr(importlib.import_module(mod), cls)(a["pack"], backend="mlx", cfg=cfg); W.mlx_experts_mm = None
    for nm in sorted(g.weight_names()): W(nm)
    cap = int(a.get("cap", 4096 + 64))
    st = Stepper(Executor(g, MLXBackend(), W, new_state_fixed(cap)), chunk=256)
    return MlxStepperAdapter(st, _tokenizer(a.get("tok")), a.get("chunk", 64), cap)


class PkgAdapter:
    """kyojin_mlx.ernie5_5.Model (float / stored-width weights) with a cache, run in chunks: the tiny-ERNIE route of the gate."""
    def __init__(self, model, tokenize, chunk=64):
        self.m, self.tokenize, self.chunk = model, tokenize, int(chunk)

    def logits(self, ids):
        import mlx.core as mx
        cache, out, ids = self.m.make_cache(), [], list(ids)
        for a in range(0, len(ids), self.chunk):
            r = self.m(mx.array([ids[a:a + self.chunk]]), cache)[0]; mx.eval(r); out.append(r)
        return np.array(mx.concatenate(out, 0).astype(mx.float32), copy=False)


def mlx_pkg(arg):
    """Checkpoint dir (config.json + *.safetensors, checkpoint names) through the kyojin_mlx package model, any size (tiny test model,
    dequantised variants). arg: dir=<model dir> tok=<tokenizer.json> [chunk=64]. kyojin_mlx from sys.path or $KYOJIN_MLX_PATH."""
    import glob, os, sys
    import mlx.core as mx
    p = os.environ.get("KYOJIN_MLX_PATH")
    if p and p not in sys.path: sys.path.insert(0, p)
    import importlib
    a = parse_arg(arg)
    cfg = json.load(open(os.path.join(a["dir"], "config.json")))           # the tiny model keeps its sizes (vha_rank...) under "_tiny": ModelConfig reads them
    mod, mname, cname = _by_type(PKG_MODELS, cfg, "mlx_pkg")
    pm = importlib.import_module(mod); Model, ModelConfig = getattr(pm, mname), getattr(pm, cname)
    w = {}
    for f in sorted(glob.glob(os.path.join(a["dir"], "*.safetensors"))): w.update(mx.load(f))
    m = Model(ModelConfig.from_dict(cfg)); m.load_weights(list(m.sanitize(w).items()), strict=True)
    return PkgAdapter(m, _tokenizer(a.get("tok")), a.get("chunk", 64))



# ----------------------------------------------------------------------------------------------------------------------------- CUDA graph paths
class LazyTopK:
    """[T, V] logits kept as the top-K logits + indices + exact logsumexp per position; rows are rebuilt on slicing (the tail is a flat filler of the exact remaining mass).
    quality_gate.to_np leaves it alone (lazy_rows), the gate only ever slices it by chunk."""
    lazy_rows = True

    def __init__(self, vals, idx, lse, V):
        self.vals, self.idx, self.lse, self.V = vals, idx, lse, int(V)
        self.shape = (len(vals), self.V)

    def __len__(self): return len(self.vals)

    def __getitem__(self, sl):
        if not isinstance(sl, slice): raise TypeError("LazyTopK is sliced by rows only")
        v = self.vals[sl].astype(np.float64); i = self.idx[sl]; l = self.lse[sl].astype(np.float64); K = v.shape[1]
        rest = np.clip(1.0 - np.exp(v - l[:, None]).sum(-1), 1e-12, 1.0)
        fill = (l + np.log(rest / max(self.V - K, 1))).astype(np.float32)
        out = np.repeat(fill[:, None], self.V, 1)
        np.put_along_axis(out, i.astype(np.int64), v.astype(np.float32), 1)
        return out


def _gather(rows, V, topk, dense_bytes=256 << 20):
    """rows: list of GPU float tensors [n_i, V] (consumed now) -> np [T, V] float32 when small, else LazyTopK"""
    import torch
    x = torch.cat([r.reshape(-1, r.shape[-1]).float() for r in rows], 0) if len(rows) > 1 else rows[0].reshape(-1, rows[0].shape[-1]).float()
    if x.shape[0] * x.shape[1] * 4 <= dense_bytes: return x.cpu().numpy()
    vals, idx = x.topk(int(topk), -1)
    return LazyTopK(vals.cpu().numpy(), idx.cpu().numpy().astype(np.int32), torch.logsumexp(x.double(), -1).float().cpu().numpy(), x.shape[1])


class _Collect:
    """per-step logits of static output tensors: small dense rows are cloned, long runs are reduced to top-K on the GPU right away (no host sync per step)"""
    def __init__(self, topk, V=None):
        self.topk, self.dense, self.top, self.n, self.V = int(topk), [], [], 0, V

    def add(self, x):                                           # x [n, V] (static tensor ok)
        import torch
        x = x.reshape(-1, x.shape[-1]).float(); self.V = x.shape[1]
        if self.n * self.V * 4 <= (256 << 20) and not self.top:
            self.dense.append(x.clone())
        else:
            if self.dense:                                      # crossing the dense budget: convert what we have
                self._flush()
            self._top(x)
        self.n += x.shape[0]

    def _flush(self):
        import torch
        d = torch.cat(self.dense, 0); self.dense = []; self._top(d)

    def _top(self, x):
        import torch
        v, i = x.topk(self.topk, -1); self.top.append((v, i.int(), torch.logsumexp(x.double(), -1).float()))

    def result(self):
        import torch
        if not self.top: return torch.cat(self.dense, 0).cpu().numpy()
        if self.dense: self._flush()
        v, i, l = (torch.cat(z, 0).cpu().numpy() for z in zip(*self.top))
        return LazyTopK(v, i, l, self.V)


_KINDS = {"qwen": "qwen38", "ernie": "ernie55"}               # model_type substring -> tools/decensor/adapters.py name


class CudaGraphAdapter:
    def __init__(self, pack, mode="plain", tok=None, kv="fp16", topk=2048, depth=3, rows=8, seed=0):
        import torch
        if kv != "fp16":
            if kv != "tq6": raise ValueError("kv must be fp16 or tq6")
            try: import kyojin_core.kv.tq_static  # noqa: F401
            except ImportError: raise SystemExit("kv=tq6 needs ship/qwen-tqkv (kyojin_core.kv.tq_static) in this tree")
            os.environ["KYOJIN_KV_TQ"] = "1"
        else:
            os.environ["KYOJIN_KV_TQ"] = "0"
        here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, "decensor")); sys.path.insert(0, os.path.join(here, ".."))
        import adapters as dec                                  # tools/decensor/adapters.py
        mt = str(json.load(open(os.path.join(pack, "config.json"))).get("model_type", "") or json.load(open(os.path.join(pack, "config.json"))).get("text_config", {}).get("model_type", "")).lower()
        kind = next((v for k, v in _KINDS.items() if k in mt), None)
        if kind is None: raise SystemExit(f"cuda adapter: no decensor adapter for model_type {mt!r} (known: {sorted(_KINDS)})")
        self.torch, self.mode, self.topk, self.depth, self.rows, self.seed, self.runs = torch, mode, int(topk), int(depth), int(rows), int(seed), 0
        self.M = dec.load(kind, pack, "cuda"); self.dev = torch.device("cuda")
        self.tokenize = _tokenizer(tok or os.path.join(pack, "tokenizer.json"))
        self.ex = self.g1 = self.gm = None
        if mode not in ("plain", "spec", "batch"): raise ValueError("mode must be plain|spec|batch")

    def _executor(self):
        from kyojin_core.graph.exec import Executor
        from kyojin_core.backends.cuda.graph_decode import GraphDecode
        if self.ex is None:
            self.ex = Executor(self.M.graph, self.M.backend, self.M.weights, self.M.new_state)
            self.g1 = GraphDecode(self.ex, rows=1)
            if self.mode == "spec":
                from kyojin_core.spec.state_iface import verify_pass
                self.gm = GraphDecode(self.ex, rows=self.depth + 1, wrap=verify_pass)
        return self.ex

    def _first(self, ex, ids):
        from kyojin_core.spec.state_iface import head_last_row
        t = self.torch.as_tensor(ids[:1], dtype=self.torch.long, device=self.dev)
        with head_last_row():
            o = ex.run(tokens=t, pos=self.torch.arange(0, 1, device=self.dev), head_rows="all")
        return o["logits"].reshape(-1, o["logits"].shape[-1])[-1:]

    def logits(self, ids):
        ids = [int(i) for i in ids]; self.runs += 1
        return getattr(self, "_" + self.mode)(ids)

    def _plain(self, ids):
        from kyojin_core.spec.state_iface import reset_states
        from kyojin_core.backends.cuda.graph_decode import reserve
        ex = self._executor(); reset_states(ex.state)
        c = _Collect(self.topk); c.add(self._first(ex, ids)); reserve(ex, len(ids) + 4)
        for i in range(1, len(ids)): c.add(self.g1.step(ids[i], i))
        return c.result()

    def _spec(self, ids):
        import random
        from kyojin_core.spec.state_iface import arm_states, reset_states, rewind_states, snapshot_states
        from kyojin_core.backends.cuda.graph_decode import reserve
        ex = self._executor(); R = self.depth + 1; rng = random.Random(self.seed * 1000 + self.runs)
        reset_states(ex.state); arm_states(ex.state, R)
        c = _Collect(self.topk); c.add(self._first(ex, ids)); L = len(ids); reserve(ex, L + R + 2)
        i = 1
        while i < L:
            toks = ids[i:i + R]; toks = toks + [toks[-1]] * (R - len(toks))      # padding rows past the end: causal, cannot change earlier rows
            k = min(rng.randint(1, R), L - i); sn = snapshot_states(ex.state)
            out = self.gm.run(toks, i)["logits"]
            c.add(out.reshape(R, -1)[:k])
            if k < R: assert rewind_states(ex.state, sn, k, rows=R), "in-place rewind refused"
            i += k
        return c.result()

    def _batch(self, ids):
        from kyojin_core.graph.sessions import SessionPool
        from kyojin_core.spec.state_iface import head_last_row
        torch, dev, L = self.torch, self.dev, len(ids)
        def run(ex, part, p0):
            t = torch.as_tensor(list(part), dtype=torch.long, device=dev)
            with head_last_row():
                o = ex.run(tokens=t, pos=torch.arange(p0, p0 + t.numel(), device=dev), head_rows="last")
            return o["logits"].reshape(-1, o["logits"].shape[-1])[-1]
        p = SessionPool(self.M.graph, self.M.backend, self.M.weights, self.M.new_state, max_ctx=L + 4, max_sessions=self.rows, run=run, chunk=2048)
        p.dev = dev
        seqs = [ids[(97 * k) % L:] + ids[:(97 * k) % L] for k in range(self.rows)]       # row 0 = the prompt under test, the others = other content of the same length
        sids = [p.open() for _ in seqs]
        c = _Collect(self.topk)
        for s, q in zip(sids, seqs): p.prefill(s, q[:1])
        c.add(p.sess[sids[0]]["logits"])
        for i in range(1, L):
            lg = p.decode_batch({s: q[i] for s, q in zip(sids, seqs)})
            c.add(lg[sids[0]])                                      # a row of a static tensor: consumed now
        del p; import gc; gc.collect(); torch.cuda.empty_cache()
        return c.result()


def cuda(arg):
    a = parse_arg(arg)
    return CudaGraphAdapter(a["pack"], a.get("mode", "plain"), a.get("tok"), a.get("kv", "fp16"), a.get("topk", 2048), a.get("depth", 3), a.get("rows", 8), a.get("seed", 0))

# old names (kept: existing job files and docs use them)
ernie_rocm, ernie_mlx, ernie_pkg = rocm_graph, mlx_graph, mlx_pkg


def mlx_engine(arg):
    """Any pack the MLX server loads (load_meta + stepper_builder): the served stepper, flags from the environment. arg: pack=<dir> [chunk=64] [ctx=8192]"""
    from kyojin_core.server.mlx_engine import MlxEngine
    from kyojin_core.server.mlx_meta import load_meta
    a = parse_arg(arg)
    meta = load_meta(a["pack"])
    eng = MlxEngine.from_pack(meta, int(a.get("ctx", 8192)), slots=1)
    tok = meta.tokenizer
    st = eng.make_stepper()

    class _Un:                                   # the served stepper may return (logits, aux...): keep the logits
        def __init__(self, st): self._st = st; self.ex = st.ex
        n = property(lambda s: s._st.n, lambda s, v: setattr(s._st, "n", v))
        def prefill(self, ids): r = self._st.prefill(ids); return r[0] if isinstance(r, (tuple, list)) else r
        def step(self, ids, rows="last"): r = self._st.step(ids, rows=rows); return r[0] if isinstance(r, (tuple, list)) else r
    return MlxStepperAdapter(_Un(st), lambda s: list(tok.encode(s)), a.get("chunk", 64), None)
