"""Run-to-run determinism probe (GPU job, one model load): finds WHERE two runs of the same prompt through the same engine path differ.

Path = the quality gate adapter ernie_rocm (v2): GraphRunner + TorchRocmBackend + HcHybridExl3Weights(linear="k1"), teacher forced, chunks that
continue one cache, head_rows="all", attention buffers sized max_ctx = prompt + 64, torch.no_grad.

Two measurements per (chunk size, toggle):
  e2e    N runs of the prompt, chunk-interleaved (run 0 .. N-1 of chunk c, each on its own cache = N independent runs), logits of every run i
         against run 0: KL mean / max, top-1 flips, max |diff|, first differing position. deterministic = every max |diff| == 0.
  nodes  (--nodes, chunk sizes listed there) the graph is executed NODE BY NODE twice: every node runs on the same inputs (B gets clones) and on
         a copy of the same pre-node state, outputs and post-node states are compared, B is discarded (resync). A difference at a node is then
         produced BY that node (not inherited). Reported: the first differing (chunk, node, block, layer, row / position), a histogram by block
         (op type) of nodes with differences + max |diff|, the top nodes, int outputs (moe_route sel) with flipped rows.
Toggles (env vars are read per call by the engine, so they are flipped in-process; torch-level modes are set / restored):
{TOGGLES}
Usage on the Strix (background job, done file):
  nohup python tools/determinism_probe.py --pack <pack> --tok <tokenizer.json> --tokens 4096 --runs 2 --chunks 512,4096 \\
        --toggles all --nodes 512 --out det.json --done det.done > det.log 2>&1 &
  --rows ids.json (a json list of token ids) instead of the gate long prompt; --random N = N seeded random ids (no tokenizer).
  --toggle name:K=V,K=V adds a custom env toggle. Tiny CPU self-test: tests/tools/test_determinism_probe.py."""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _torch_det(on):
    from kyojin_core import determinism
    prev = determinism.apply_torch(on)
    return lambda: determinism.restore_torch(prev)


def _blas(lib):
    def f(on):
        import torch
        prev = torch.backends.cuda.preferred_blas_library()
        torch.backends.cuda.preferred_blas_library(lib)
        return lambda: torch.backends.cuda.preferred_blas_library(prev)
    return f


# name -> (env, torch-level setter or None, what it isolates)
TOGGLES = {
    "base": ({}, None, "default path"),
    "deterministic": ({"KYOJIN_DETERMINISTIC": "1"}, _torch_det, "the fix: fixed-order MoE combine + torch deterministic algorithms (rocBLAS no atomics)"),
    "moe_comb_only": ({"KYOJIN_DETERMINISTIC": "1"}, None, "only the fixed-order MoE combine (graph/expert_pass), torch mode untouched"),
    "torch_det": ({}, _torch_det, "only torch.use_deterministic_algorithms(True, warn_only) (rocBLAS atomics off, det. index_add_)"),
    "blas_rocblas": ({}, _blas("cublas"), "torch GEMMs on rocBLAS (preferred_blas_library('cublas'))"),
    "blas_hipblaslt": ({}, _blas("cublaslt"), "torch GEMMs on hipBLASLt"),
    "exl3_gemv_off": ({"EXL3_GEMV": "0"}, None, "exllamav3 ROCm <= 16-row GEMV off (reconstruct + hgemm)"),
    "exl3_tune_off": ({"EXL3_DENSE_GEMM_TUNE": "0"}, None, "exllamav3 tuned rocBLAS solutions off (untuned hipblas path)"),
}
__doc__ = __doc__.replace("{TOGGLES}", "\n".join("  %-16s %s" % (k, v[2]) for k, v in TOGGLES.items()))


@contextlib.contextmanager
def toggled(name, table=TOGGLES):
    env, fn, _ = table[name]
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    undo = fn(True) if fn else None
    try:
        yield
    finally:
        if undo:
            undo()
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _no_grad():
    try:
        import torch
        return torch.no_grad()
    except ImportError:
        return contextlib.nullcontext()


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _f32(t):
    import torch
    t = t if torch.is_tensor(t) else torch.as_tensor(np.asarray(t))
    return t.detach().float()


# ------------------------------------------------------------------ runner side
def new_cache(runner, n_tokens):
    c = runner.make_cache()
    for st in c.states.values():                               # prompt-sized attention buffers, as the gate adapter v2 / the session pool
        if isinstance(st, dict):
            st["max_ctx"] = n_tokens + 64
    return c


def inputs(runner, cache, ids):
    return {"tokens": runner.to_dev(list(ids)), "pos": runner.to_dev(list(range(cache.pos, cache.pos + len(ids)))), "head_rows": "all"}


def run_chunk(runner, cache, ids):
    """one chunk through Executor.run (the gate path) -> logits [len(ids), V] float tensor"""
    r = runner
    r.ex.state = cache.states
    out = r.ex.run(**inputs(r, cache, ids))["logits"]
    cache.pos += len(ids)
    out = _f32(out)
    return out.reshape(len(ids), -1)


def _kl_rows(a, b):
    import torch
    la, lb = torch.log_softmax(a.double(), -1), torch.log_softmax(b.double(), -1)
    return (la.exp() * (la - lb)).sum(-1)


def e2e(runner, ids, chunk, runs):
    """N chunk-interleaved runs; stats of run i vs run 0"""
    import torch
    caches = [new_cache(runner, len(ids)) for _ in range(runs)]
    acc = [{"kl": [], "flip": 0, "max_abs": 0.0, "first_pos": None, "first_chunk": None, "n_pos_diff": 0, "nan": False} for _ in range(runs - 1)]
    t0 = time.time()
    for ci, a in enumerate(range(0, len(ids), chunk)):
        part = ids[a:a + chunk]
        outs = [run_chunk(runner, c, part) for c in caches]
        ref = outs[0]
        for i, o in enumerate(outs[1:]):
            s = acc[i]
            d = (o - ref).abs()
            rows = d.reshape(len(part), -1).amax(-1)
            s["nan"] |= bool(torch.isnan(o).any() or torch.isnan(ref).any())
            s["max_abs"] = max(s["max_abs"], float(torch.nan_to_num(rows, nan=float("inf")).max()))
            nz = torch.nonzero(rows != 0).flatten()
            s["n_pos_diff"] += int(nz.numel())
            if nz.numel() and s["first_pos"] is None:
                s["first_pos"], s["first_chunk"] = a + int(nz[0]), ci
            s["kl"].append(_kl_rows(ref, o).cpu())
            s["flip"] += int((ref.argmax(-1) != o.argmax(-1)).sum())
    _sync()
    res = []
    for s in acc:
        kl = torch.cat(s.pop("kl")).numpy() if s["kl"] else np.zeros(0)
        res.append(dict(s, kl_mean=float(kl.mean()) if kl.size else 0.0, kl_max=float(kl.max()) if kl.size else 0.0, top1_flip=s.pop("flip") / max(1, len(ids))))
    return {"chunk": chunk, "runs": runs, "positions": len(ids), "vs_run0": res,
            "deterministic": all(r["max_abs"] == 0.0 and not r["nan"] for r in res), "sec": round(time.time() - t0, 2)}


# ------------------------------------------------------------------ node by node (resync)
def _layer(node_id):
    h = node_id.split(".", 1)[0]
    return int(h[1:]) if h[:1] == "l" and h[1:].isdigit() else None


def _clone(v):
    import torch
    return v.clone() if torch.is_tensor(v) else v


def _cmp(a, b):
    """-> None (equal) | {"max_abs", "rows", "first_row", "kind"} for tensors; nested tuples / dicts are walked"""
    import torch
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape:
            return {"kind": "shape", "max_abs": float("inf"), "rows": -1, "first_row": 0, "shapes": [list(a.shape), list(b.shape)]}
        if a.numel() == 0 or torch.equal(a, b):
            return None
        ne = (a != b)
        if a.is_floating_point():
            ne &= ~(torch.isnan(a) & torch.isnan(b))
        if not bool(ne.any()):
            return None
        R = a.shape[0] if a.dim() else 1
        rows = ne.reshape(R, -1).any(-1)
        idx = torch.nonzero(rows).flatten()
        d = (a.double() - b.double()).abs()[ne] if a.is_floating_point() else (a.long() - b.long()).abs()[ne].double()
        return {"kind": "float" if a.is_floating_point() else "int", "max_abs": float(torch.nan_to_num(d, nan=float("inf")).max()),
                "rows": int(idx.numel()), "first_row": int(idx[0]), "ref_absmax": float(a.double().abs().max()) if a.is_floating_point() else None}
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        best = None
        for x, y in zip(a, b):
            c = _cmp(x, y)
            if c and (best is None or c["max_abs"] > best["max_abs"]):
                best = c
        return best
    if isinstance(a, dict) and isinstance(b, dict):
        best = None
        for k in a:
            if k in b:
                c = _cmp(a[k], b[k])
                if c and (best is None or c["max_abs"] > best["max_abs"]):
                    best = dict(c, key=str(k))
        return best
    try:
        return None if a == b else {"kind": "value", "max_abs": float("inf"), "rows": -1, "first_row": 0}
    except Exception:
        return None


def lockstep_chunk(ex, vals, record, chunk_idx, pos0):
    """Executor.run body (graph/exec.py) with every node executed twice: A = the real run (inputs, state), B = clones of the inputs + a deep
    copy of the pre-node state. Differences are appended to `record`; A's outputs continue (B dropped = resync)."""
    from kyojin_core.graph.exec import CATALOG, GraphError
    g, be = ex.g, ex.be
    vals = dict(vals)
    vals.setdefault("head_rows", "last")
    last = {}
    for i, n in enumerate(g.nodes):
        for v in n.ins:
            last[v] = i
    keep = set(g.outputs)
    for i, n in enumerate(g.nodes):
        spec = CATALOG[n.block]
        kw = dict(n.params)
        for role, name in n.weights.items():
            t = ex.w(name)
            if t is None and (role + "?") not in spec.weights:
                raise GraphError(f"{n.id}: weight {name} ({role}) not found")
            kw[role] = t
        st_b = None
        if n.state:
            st_b = copy.deepcopy(ex.state[n.state])
            kw["state"] = ex.state[n.state]
        ins = [vals[v] for v in n.ins]
        ins_b = [_clone(v) for v in ins]
        if ex._node_aware:
            be._cur = n
        out_b = getattr(be, n.block)(*ins_b, **dict(kw, **({"state": st_b} if n.state else {})))
        if ex._node_aware:
            be._cur = n
        out = getattr(be, n.block)(*ins, **kw)
        if ex.patch and n.id in ex.patch:
            out, out_b = ex.patch[n.id](out), ex.patch[n.id](out_b)
        if len(n.outs) == 1:
            out, out_b = (out,), (out_b,)
        if len(out) != len(n.outs):
            raise GraphError(f"{n.id}: block {n.block} returned {len(out)} values, graph expects {len(n.outs)}")
        for o, a, b in zip(n.outs, out, out_b):
            c = _cmp(a, b)
            if c:
                record.append(dict(c, chunk=chunk_idx, node=n.id, block=n.block, layer=_layer(n.id), out=o, where="out",
                                   pos=pos0 + c["first_row"] if c["rows"] >= 0 else None))
        if n.state:
            c = _cmp(ex.state[n.state], st_b)
            if c:
                record.append(dict(c, chunk=chunk_idx, node=n.id, block=n.block, layer=_layer(n.id), out=n.state, where="state", pos=None))
        del out_b, ins_b, st_b
        vals.update(zip(n.outs, out))
        for v in set(n.ins):
            if last.get(v) == i and v not in keep and v in vals:
                del vals[v]
    return {o: vals[o] for o in g.outputs}


def nodes(runner, ids, chunk, top=25):
    """node-by-node localisation over the whole prompt (one run, every node doubled)"""
    r = runner
    cache = new_cache(r, len(ids))
    record = []
    t0 = time.time()
    for ci, a in enumerate(range(0, len(ids), chunk)):
        part = ids[a:a + chunk]
        r.ex.state = cache.states
        lockstep_chunk(r.ex, inputs(r, cache, part), record, ci, a)
        cache.pos += len(part)
    _sync()
    by = {}
    for x in record:
        b = by.setdefault(x["block"], {"diffs": 0, "nodes": set(), "max_abs": 0.0, "rows": 0, "state_diffs": 0, "int_diffs": 0})
        b["diffs"] += 1; b["nodes"].add(x["node"]); b["max_abs"] = max(b["max_abs"], x["max_abs"]); b["rows"] += max(0, x["rows"])
        b["state_diffs"] += x["where"] == "state"; b["int_diffs"] += x["kind"] == "int"
    for b in by.values():
        b["nodes"] = len(b["nodes"])
    hist = {}
    for x in record:                                           # log10 buckets of max |diff| per block
        if x["max_abs"] > 0 and np.isfinite(x["max_abs"]):
            k = "1e%d" % int(np.floor(np.log10(x["max_abs"])))
            hist.setdefault(x["block"], {}).setdefault(k, 0)
            hist[x["block"]][k] += 1
    return {"chunk": chunk, "positions": len(ids), "n_diffs": len(record), "first": record[0] if record else None,
            "by_block": dict(sorted(by.items(), key=lambda kv: -kv[1]["diffs"])), "hist_max_abs": hist,
            "top": sorted(record, key=lambda x: -x["max_abs"])[:top], "deterministic": not record, "sec": round(time.time() - t0, 2)}


# ------------------------------------------------------------------ driver
def probe(runner, ids, chunks=(512,), runs=2, toggles=("base",), node_chunks=(), table=TOGGLES, log=print):
    rep = {"e2e": [], "nodes": []}
    with _no_grad():
        for tg in toggles:
            for ch in chunks:
                with toggled(tg, table):
                    e = e2e(runner, ids, ch, runs)
                e["toggle"] = tg
                rep["e2e"].append(e)
                v = e["vs_run0"][0] if e["vs_run0"] else {}
                log("e2e  %-16s chunk %5d  det=%s  kl_mean=%.3g  flips=%.4f  max_abs=%.3g  first_pos=%s  (%.1fs)"
                    % (tg, ch, e["deterministic"], v.get("kl_mean", 0), v.get("top1_flip", 0), v.get("max_abs", 0), v.get("first_pos"), e["sec"]))
        for ch in node_chunks:
            with toggled("base", table):
                n = nodes(runner, ids, ch)
            n["toggle"] = "base"
            rep["nodes"].append(n)
            f = n["first"] or {}
            log("nodes chunk %5d  diffs=%d  first=%s %s L%s chunk %s pos %s max_abs %.3g  (%.1fs)"
                % (ch, n["n_diffs"], f.get("node"), f.get("block"), f.get("layer"), f.get("chunk"), f.get("pos"), f.get("max_abs", 0), n["sec"]))
    base = {e["chunk"]: e for e in rep["e2e"] if e["toggle"] == "base"}
    fixes = sorted({e["toggle"] for e in rep["e2e"] if e["toggle"] != "base" and e["deterministic"] and e["chunk"] in base and not base[e["chunk"]]["deterministic"]})
    rep["verdict"] = {"base_deterministic": {str(c): e["deterministic"] for c, e in base.items()}, "toggles_that_remove_it": fixes,
                      "first_node": (rep["nodes"][0]["first"] if rep["nodes"] else None)}
    return rep


def build_ernie_runner(pack, cfg=None, device="cuda", dtype="f32"):
    """same objects as tools/quality_gate_adapters.py:ernie_rocm"""
    import torch
    from kyojin_core.add.wire import GraphRunner
    from kyojin_core.backends.torch_ref import new_state
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph.builders import build
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    c = json.load(open(cfg or pack.rstrip("/") + "/config.json"))
    g = build(c)
    W = HcHybridExl3Weights(pack, cfg=c, dtype=dtype, device=device, linear="k1")
    B = TorchRocmBackend(device)
    return GraphRunner(g, B, W, getattr(B, "new_state", new_state), lambda ids: torch.tensor(ids, dtype=torch.long, device=device))


def gate_long_ids(tok, n):
    """the quality gate's long prompt: long_seed texts repeated to n tokens (tools/quality_gate.py build_inputs)"""
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(tok)
    d = json.load(open(os.path.join(HERE, "quality_gate_prompts.json"), encoding="utf-8"))
    base = []
    for s in d["long_seed"]:
        base += list(t.encode(s, add_special_tokens=False).ids)
    return (base * (n // len(base) + 1))[:n]


def _ints(s):
    return [int(x) for x in str(s).split(",") if x.strip()]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True); ap.add_argument("--cfg"); ap.add_argument("--tok")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--dtype", default="f32")
    ap.add_argument("--tokens", type=int, default=4096); ap.add_argument("--rows"); ap.add_argument("--random", type=int)
    ap.add_argument("--runs", type=int, default=2); ap.add_argument("--chunks", default="512,4096")
    ap.add_argument("--toggles", default="base,deterministic,moe_comb_only,torch_det", help="comma list or 'all': " + ",".join(TOGGLES))
    ap.add_argument("--toggle", action="append", default=[], help="custom env toggle name:K=V,K=V")
    ap.add_argument("--nodes", default="512", help="chunk sizes of the node-by-node pass ('' = none)")
    ap.add_argument("--out", required=True); ap.add_argument("--done")
    a = ap.parse_args(argv)
    table = dict(TOGGLES)
    for spec in a.toggle:
        name, _, kv = spec.partition(":")
        table[name] = (dict(p.split("=", 1) for p in kv.split(",") if p), None, "custom: " + kv)
    tg = list(table) if a.toggles == "all" else [t for t in a.toggles.split(",") if t]
    tg += [s.partition(":")[0] for s in a.toggle if s.partition(":")[0] not in tg]
    if "base" not in tg:
        tg.insert(0, "base")
    if a.rows:
        ids = [int(x) for x in json.load(open(a.rows))][:a.tokens]
    elif a.random:
        ids = np.random.default_rng(0).integers(0, 1000, a.random).tolist()
    else:
        ids = gate_long_ids(a.tok, a.tokens)
    try:
        return _run(a, ids, tg, table)
    except BaseException as e:
        if a.done:
            open(a.done, "w").write("fail %r\n" % (e,))
        raise


def _run(a, ids, tg, table):
    t0 = time.time()
    r = build_ernie_runner(a.pack, a.cfg, a.device, a.dtype)
    load = time.time() - t0
    rep = probe(r, ids, _ints(a.chunks), a.runs, tg, _ints(a.nodes), table, log=lambda s: print(s, flush=True))
    import torch
    rep["meta"] = {"pack": a.pack, "device": a.device, "dtype": a.dtype, "positions": len(ids), "runs": a.runs, "load_sec": round(load, 1),
                   "torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
                   "env": {k: v for k, v in os.environ.items() if k.startswith(("KYOJIN_", "EXL3_", "ROCBLAS_", "HIPBLASLT_", "TORCH_BLAS", "HIP_", "EXLLAMAV3_"))}}
    json.dump(rep, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(rep["verdict"], default=str), flush=True)
    if a.done:
        open(a.done, "w").write("ok\n")
    return rep


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(HERE))
    main()
