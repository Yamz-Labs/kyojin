#!/usr/bin/env python
"""Where does a model's load time go? Works on ANY pack: the PACK dir + its config.json (model_type) decide what is hooked and loaded.
Always hooked: the core loader helpers (kyojin_core.weights.fastload: threaded reads, device copy, widening), the safetensors reader, Triton compiles,
EXL3 kernel builds. Family hooks (ERNIE's HcHybridExl3Weights / PackSource ...) are added only when the pack's model_type is that family.

    python tools/profile_load.py PACK out.json [--slots 8] [--ctx 12000] [--no-warmup]     # full server load (load_pack + engine + warm-up), GPU
    python tools/profile_load.py PACK out.json --weights-only [--device cpu]                              # open the pack + read every tensor through the core helpers, no engine
    python tools/profile_load.py synthetic[:ernie|:qwen] out.json                                         # tiny CPU mode: synthetic pack of that family, no GPU, no engine

JSON: {"env", "stages": [{name, s}], "groups": {label: {n, s, bytes, MBps}}, "triton": {...}, "top": [slowest single calls], "total_s"}.
Group times are INCLUSIVE and nested (weights.t contains read.raw; weights.lin contains read.parts and exl3.op_init), so do not add them up: the
`stages` list is the non-overlapping wall-clock split. Per-tensor groups use the key with digits folded to N (model.layers.N.self_attn.q_proj)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

G = {}                       # label -> [n, seconds, bytes]
TOP = []                     # (seconds, label)
_LOCK = threading.Lock()


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:                                                   # noqa: BLE001
        pass


def _fold(s):
    return re.sub(r"\d+", "N", str(s))


def rec(label, dt, nbytes=0):
    with _LOCK:
        g = G.setdefault(label, [0, 0.0, 0])
        g[0] += 1
        g[1] += dt
        g[2] += nbytes
        TOP.append((dt, label))
        if len(TOP) > 400:
            TOP.sort(reverse=True)
            del TOP[100:]


def wrap(obj, attr, label, key=None, nbytes=None, sync=False):
    """replace obj.attr by a timed wrapper; key(args) names the group suffix, nbytes(result) counts bytes"""
    f = getattr(obj, attr)

    def w(*a, **k):
        t0 = time.perf_counter()
        r = f(*a, **k)
        if sync:
            _sync()
        dt = time.perf_counter() - t0
        lab = label
        if key is not None:
            try:
                lab = f"{label}[{_fold(key(*a, **k))}]"
            except Exception:                                           # noqa: BLE001
                pass
        rec(lab, dt, nbytes(r) if nbytes else 0)
        return r
    w.__wrapped__ = f
    setattr(obj, attr, w)


def _tbytes(r):
    try:
        if hasattr(r, "numel"):
            return r.numel() * r.element_size()
        if isinstance(r, dict):
            return sum(_tbytes(v) for v in r.values())
        if isinstance(r, list):
            return sum(_tbytes(v) for v in r)
    except Exception:                                                   # noqa: BLE001
        pass
    return 0


def instrument(model_type=""):
    """core hooks always; family hooks by the pack's model_type (ernie* -> the ERNIE EXL3 loader)"""
    from kyojin_core.weights import fastload as F
    wrap(F, "read_tensor_groups", "read.groups(threads)", nbytes=_tbytes)
    wrap(F, "read_many", "read.many(threads)", nbytes=_tbytes)
    wrap(F, "read_weight", "read.tensor", key=lambda o, t, *a, **kw: t.name, nbytes=_tbytes)
    wrap(F, "widen", "weights.widen", nbytes=_tbytes)
    from kyojin_core.weights import array_bind as AB
    wrap(AB, "tensor_f32", "weights.dequant", key=lambda o, t, *a, **kw: t.name, nbytes=_tbytes)
    if model_type.startswith("ernie"):
        _instrument_ernie()
    try:
        from kyojin_core.backends import exl3_kernels as K
        from kyojin_core.graph.exl3_experts import ExpertStack
        wrap(K.Exl3Op, "__init__", "exl3.op_init(LinearEXL3 build)", sync=True)
        wrap(ExpertStack, "__init__", "exl3.expert_stack", sync=True)
        wrap(K, "served_linear", "exl3.served_linear(import ext)")
        wrap(K, "moe_experts_dec", "exl3.first_moe_call", sync=True)
    except Exception as e:                                              # noqa: BLE001
        G["_instrument_error.exl3"] = [1, 0.0, 0]
        print("exl3 hooks:", e)
    try:
        import triton.compiler.compiler as tc
        wrap(tc, "compile", "triton.compile", key=lambda src, *a, **k: getattr(getattr(src, "fn", None), "__name__", "?"))
    except Exception:                                                   # noqa: BLE001
        pass


def _instrument_ernie():
    from kyojin_core.weights import hc_hybrid_exl3 as E
    from kyojin_core.weights import hc_hybrid_hf as E0
    wrap(E.PackSource, "raw", "read.raw", key=lambda self, k, *a, **kw: k, nbytes=_tbytes)
    wrap(E.PackSource, "parts", "read.parts", key=lambda self, stem, *a, **kw: stem, nbytes=_tbytes)
    wrap(E.PackSource, "parts_many", "read.parts_many(threads)", nbytes=_tbytes)
    wrap(E.HcHybridExl3Weights, "_lin", "weights.lin", key=lambda self, stem, *a, **kw: stem)
    wrap(E.HcHybridExl3Weights, "_t", "weights.t", key=lambda self, k, *a, **kw: k)
    wrap(E.HcHybridExl3Weights, "_f8", "weights.f8", key=lambda self, k, *a, **kw: k)
    wrap(E.HcHybridExl3Weights, "_to_dev", "weights.to_dev")
    wrap(E0.HcHybridWeights, "_out", "weights.out(np->torch dtype)", nbytes=_tbytes)
    wrap(E0.HcHybridWeights, "_f8", "weights.f8_base")
    wrap(E.HcHybridExl3Weights, "__call__", "weights.resolve", key=lambda self, name, *a, **kw: name)
    wrap(E.Exl3ExpertMat, "get", "experts.get", key=lambda self, e: f"{self.P}{self.w}")


def _dir_stat(d):
    n = tot = 0
    for r, _, fs in os.walk(d):
        for f in fs:
            n += 1
            try:
                tot += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return {"dir": d, "files": n, "MB": round(tot / 2 ** 20, 1)}


def synthetic_pack(d):
    import torch
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(0)
    D, NE = 32, 8
    P = "model.layers.1."
    T = {}
    for e in range(NE):
        for w in ("w1", "w2", "w3"):
            for k, v in {"trellis": torch.randint(-2 ** 15, 2 ** 15, (D // 16, D // 16, 32), generator=g, dtype=torch.int16),
                         "suh": (torch.rand(D, generator=g) + 0.5).half(), "svh": (torch.rand(D, generator=g) + 0.5).half(), "mul1": torch.tensor([1], dtype=torch.int32)}.items():
                T[f"{P}block_sparse_moe.experts.{e}.{w}.{k}"] = v
    T["model.norm.weight"] = torch.randn(D, generator=g).bfloat16()
    T["model.embed_tokens.weight"] = torch.randn(64, D, generator=g).bfloat16()
    save_file(T, os.path.join(d, "model.safetensors"))
    cfg = {"compress_ratios": [0, 0], "n_routed_experts": NE, "moe_intermediate_size": D}
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    return cfg, P, NE


def run_synthetic_ernie(stages):
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights, Exl3ExpertMat
    with tempfile.TemporaryDirectory() as d:
        t0 = time.perf_counter()
        cfg, P, NE = synthetic_pack(d)
        stages.append(("synthetic.build_pack", time.perf_counter() - t0))
        t0 = time.perf_counter()
        W = HcHybridExl3Weights(d, cfg=cfg, dtype="f32", device="cpu", linear=lambda parts, nout, kin, dt, *a: parts)
        stages.append(("weights.open(header scan)", time.perf_counter() - t0))
        t0 = time.perf_counter()
        for k in ("model.norm.weight", "model.embed_tokens.weight"):
            W._t(k)
        W._t_dev("model.embed_tokens.weight", "bf16")
        stages.append(("weights.dense", time.perf_counter() - t0))
        t0 = time.perf_counter()
        W.k1 = object()
        for w in ("w1", "w2", "w3"):
            m = Exl3ExpertMat(W, P, w, 32)
            for e in range(NE):
                m.get(e)
        stages.append(("weights.experts", time.perf_counter() - t0))


def qwen_pack(d, layers=2, D=32, V=64):
    """tiny dense Qwen-style HF pack (2 shards, bf16 / f32 mix)"""
    import torch
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    A, B = {}, {}
    A["model.embed_tokens.weight"] = torch.randn(V, D, generator=g).bfloat16()
    A["model.norm.weight"] = torch.randn(D, generator=g).bfloat16()
    A["lm_head.weight"] = torch.randn(V, D, generator=g).bfloat16()
    for i in range(layers):
        T = A if i % 2 == 0 else B
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            T[f"model.layers.{i}.{n}.weight"] = torch.randn(D, D, generator=g).bfloat16()
        T[f"model.layers.{i}.input_layernorm.weight"] = torch.randn(D, generator=g)
        T[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.randn(D, generator=g).half()
    save_file(A, os.path.join(d, "model-00001-of-00002.safetensors"))
    save_file(B, os.path.join(d, "model-00002-of-00002.safetensors"))
    cfg = {"model_type": "qwen3", "hidden_size": D, "num_hidden_layers": layers, "vocab_size": V}
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    return cfg


def read_all(pack, device, stages):
    """open the pack by its own layout (open_weights: GGUF / safetensors / EXL3) and read every plain tensor through the core helpers"""
    from kyojin_core.weights import open_weights
    from kyojin_core.weights import fastload as F
    from kyojin_core.graph.ops import get_ops
    t0 = time.perf_counter()
    ws = open_weights(pack)
    stages.append(("weights.open(header scan)", time.perf_counter() - t0))
    t0 = time.perf_counter()
    ts = [ws.get(n) for n in ws.names() if ws.get(n).fmt in ("f32", "f16", "bf16") and not ws.get(n).ssd]
    F.read_many(get_ops("torch"), ts, device)
    stages.append(("weights.read_all(plain float tensors)", time.perf_counter() - t0))
    ws.close()


def run_synthetic(kind, stages):
    if kind == "ernie":
        return run_synthetic_ernie(stages)
    if kind == "qwen":
        with tempfile.TemporaryDirectory() as d:
            t0 = time.perf_counter()
            qwen_pack(d)
            stages.append(("synthetic.build_pack", time.perf_counter() - t0))
            read_all(d, "cpu", stages)
        return None
    raise SystemExit(f"unknown synthetic kind {kind!r} (ernie | qwen)")


def run_real(a, stages):
    import torch
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from kyojin_core.chat import registry
    t0 = time.perf_counter()
    pk = load_pack(a.pack, a.device)
    _sync()
    stages.append(("load_pack(open+graph+tokenizer; weights are lazy)", time.perf_counter() - t0))
    warm = []
    if not a.no_warmup:
        fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=a.pack)
        try:
            warm = pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": "Say hello."}]}).prompt)
        except Exception:                                               # noqa: BLE001
            warm = pk.tokenizer.encode("Hello, world. " * 8)
    t0 = time.perf_counter()
    eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=max(1, a.slots), warm_ids=warm)
    _sync()
    stages.append(("engine.from_pack(SessionPool / Executor init)", time.perf_counter() - t0))
    t0 = time.perf_counter()
    eng.warmup()                                         # what the serving thread does before ready.set(): weights resolve, graph capture, Triton / HIP first calls
    _sync()
    stages.append(("engine.warmup(first forward: weight materialisation + kernel compile + capture)", time.perf_counter() - t0))
    try:
        eng.stop()
    except Exception:                                               # noqa: BLE001
        pass
    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("out")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=12000)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--weights-only", action="store_true", help="open the pack and read every plain tensor through the core helpers, no engine")
    ap.add_argument("--phases", action="store_true", help="per-phase time + bytes (open/index, graph build, read, upload, materialize, warm-up): tools/load_phases.py")
    ap.add_argument("--runs", type=int, default=1, help="--phases: N fresh processes, the first evicts the pack from the page cache (cold vs warm)")
    ap.add_argument("--probe-tokens", type=int, default=16, help="--phases: tokens of the warm-up passes (0: skip)")
    ap.add_argument("--import", dest="imports", action="append", default=[], help="module imported first; its register() is called")
    ap.add_argument("--evict", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.phases and a.runs > 1 and not a.child:
        import load_phases
        rep = load_phases.run_children(load_phases.child_argv(a), a.runs, a.out)
        json.dump(rep, open(a.out, "w"), indent=1)
        for k, (c, w) in (rep[f"{rep['first']}_vs_warm_s"] or {}).items():
            print(f"  {k:12s} {rep['first']} {c:8.3f}s  warm {w:8.3f}s")
        return
    stages, extra = [], {}
    T0 = time.perf_counter()
    synth = a.pack == "synthetic" or a.pack.startswith("synthetic:")
    mt = ""
    if synth:
        mt = "ernie" if a.pack in ("synthetic", "synthetic:ernie") else ""
    else:
        try:
            mt = str(json.load(open(os.path.join(os.path.expanduser(a.pack), "config.json"))).get("model_type", ""))
        except (OSError, ValueError):
            pass
    env = {k: os.environ.get(k) for k in ("KYOJIN_LOAD_THREADS", "KYOJIN_SERVE_DTYPE", "TRITON_CACHE_DIR", "KYOJIN_SERVED_TREE", "HOME", "XDG_CACHE_HOME")}
    from kyojin_core.weights.fastload import ensure_triton_cache   # env above = the user's own values, before the loader's default
    ensure_triton_cache()                                     # the dir the loader will use (load_pack calls it): before and after measure the SAME dir
    tdir = os.environ.get("TRITON_CACHE_DIR") or os.path.expanduser("~/.triton/cache")
    pre = _dir_stat(tdir) if os.path.isdir(tdir) else None
    instrument(mt)
    if synth:
        run_synthetic(a.pack.partition(":")[2] or "ernie", stages)
    elif a.phases:
        import load_phases
        extra = load_phases.run_phases(a, G)
        stages += [(p["name"], p["s"]) for p in extra["phases"]]
    elif a.weights_only:
        read_all(os.path.expanduser(a.pack), a.device, stages)
    else:
        extra = run_real(a, stages)
    total = time.perf_counter() - T0
    tdir2 = os.environ.get("TRITON_CACHE_DIR") or tdir
    post = _dir_stat(tdir2) if os.path.isdir(tdir2) else None
    groups = {}
    for lab, (n, s, b) in G.items():
        groups[lab] = {"n": n, "s": round(s, 3), "bytes": b, "MBps": round(b / 2 ** 20 / s, 1) if s > 0 and b else None}
    fold = {}                                                           # per-tensor labels folded again by pattern: layers.N... -> one row
    for lab, v in groups.items():
        f = fold.setdefault(lab, dict(v)) if "[" not in lab else fold.setdefault(lab.split("[")[0] + "[*]", {"n": 0, "s": 0.0, "bytes": 0, "MBps": None})
        if "[" in lab:
            f["n"] += v["n"]; f["s"] = round(f["s"] + v["s"], 3); f["bytes"] += v["bytes"]
    for v in fold.values():
        if v["s"] and v["bytes"]:
            v["MBps"] = round(v["bytes"] / 2 ** 20 / v["s"], 1)
    top = sorted(TOP, reverse=True)[:25]
    comp = {k: v for k, v in groups.items() if k.startswith("triton.compile")}
    rep = {"pack": a.pack, "model_type": mt, "synthetic": synth, "total_s": round(total, 2), "env": env, "extra": extra,
           "stages": [{"name": n, "s": round(s, 3)} for n, s in stages],
           "by_kind": dict(sorted(fold.items(), key=lambda kv: -kv[1]["s"])),
           "by_tensor": dict(sorted(groups.items(), key=lambda kv: -kv[1]["s"])[:80]),
           "triton": {"dir": tdir, **({"dir_after": tdir2} if tdir2 != tdir else {}), "cache_before": pre, "cache_after": post, "compiles": sum(v["n"] for v in comp.values()), "compile_s": round(sum(v["s"] for v in comp.values()), 2),
                      "note": "cache_before empty / files grew = cold compile; same files after = warm hit"},
           "top_calls": [{"s": round(s, 3), "what": l} for s, l in top]}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(f"total {total:.1f}s")
    for st in rep["stages"]:
        print(f"  {st['s']:8.2f}s  {st['name']}")
    for lab, v in list(rep["by_kind"].items())[:12]:
        print(f"  [{v['s']:8.2f}s n={v['n']:<6} {v['MBps'] or '-':>8} MB/s] {lab}")


if __name__ == "__main__":
    main()
