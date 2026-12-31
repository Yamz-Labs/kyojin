#!/usr/bin/env python3
"""Op bench of the prefill routed-experts op on the real model path (MLX): one load, one prefill chunk of T rows, every `moe_*` graph block other
than the router is captured with its real inputs (x, sel, w, weights, attrs), then a few layers are replayed alone (sync-fenced, median of --iters).

Reports per replayed layer: ms, useful TFLOP/s = 2 * T * k * 3 * H * F / t (H = the expert input width, F = the expert inner width from the
config moe_intermediate_size or --F), % of --peak, and the in-chunk sum of the fenced op over all layers (the OPS_BREAKDOWN 'moe-experts' number).

  PYTHONPATH=. python tools/moe_pf_op_bench.py MODEL_DIR [--T 8192] [--layers 0,mid,last] [--iters 5] [--F 2048] [--peak 97.2]
Run under ~/work/locks/gpulock mac."""
from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("KYOJIN_MAC_SPEC", "0")


def _cfg_int(cfg, *keys):
    c = cfg.get("text_config", cfg)
    for k in keys:
        if c.get(k):
            return int(c[k])
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--layers", default="0,mid,last")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--F", type=int, default=0, help="expert inner width (default: config moe_intermediate_size)")
    ap.add_argument("--peak", type=float, default=97.2, help="TFLOP/s of the reference peak (ROOFLINE: mx.matmul fp16 M8192 N17408 K5120)")
    ap.add_argument("--json", default="")
    ap.add_argument("--text", default="", help="text file(s) ','-separated, tokenized with the model's tokenizer.json (natural routing); default = the probe's id pattern")
    ap.add_argument("--sweep", action="store_true", help="also replay every captured call once in chunk order (cold weights per layer), 2 rounds")
    ap.add_argument("--arms", default="base", help="';'-separated arms, each ','-separated flag=v (ext.mlx.flags) or mod.ATTR=v (ext.mlx module attribute); "
                    "'base' = as loaded. Every arm replays the same captured inputs; max |diff| vs the first arm is reported")
    a = ap.parse_args()

    import mlx.core as mx
    from kyojin_core.engine import state_kinds  # noqa: F401
    from kyojin_core.server.mlx_engine import stepper_builder
    from kyojin_core.server.mlx_meta import load_meta

    meta = load_meta(a.model)
    fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
    s = fac(meta.path, meta.cfg, cap=2 * a.T + 1024, chunk=a.T)()
    ex = s.ex
    g = getattr(ex, "g", None) or ex.p.graph
    be = ex.be
    F = a.F or _cfg_int(meta.cfg, "moe_intermediate_size", "expert_intermediate_size", "intermediate_size")
    HL = _cfg_int(meta.cfg, "moe_latent_size")                   # latent MoE: the experts run at the latent width, not the block input width

    blocks = sorted({n.block for n in g.nodes if n.block.startswith("moe_") and "route" not in n.block})
    calls, fenced = [], collections.Counter()
    orig = {b: getattr(be, b) for b in blocks}
    depth = [0]

    def wrap(name, fn):
        def w(*args, **kw):
            if depth[0]:
                return fn(*args, **kw)
            depth[0] += 1
            try:
                mx.eval([v for v in args if isinstance(v, mx.array)])
                mx.synchronize()
                t = time.perf_counter()
                r = fn(*args, **kw)
                mx.eval([x for x in (r if isinstance(r, (tuple, list)) else (r,)) if isinstance(x, mx.array)])
                mx.synchronize()
                fenced[name] += (time.perf_counter() - t) * 1e3
                if args and isinstance(args[0], mx.array) and args[0].ndim >= 2 and args[0].shape[0] == a.T:
                    calls.append((name, args, kw))
                return r
            finally:
                depth[0] -= 1
        return w

    ids = [2000 + (i * 104729) % 30000 for i in range(a.T)]      # probe pattern: collapses the routing (ernie: 172 / 512 experts active, one expert 7815 rows)
    if a.text:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
        tt = []
        for p_ in a.text.split(","):
            tt += tok.encode(open(p_, errors="ignore").read()).ids
        if len(tt) < a.T:
            sys.exit(f"--text gives {len(tt)} tokens < T {a.T}")
        ids = tt[:a.T]
    snap = s.snapshot() if hasattr(s, "snapshot") else None
    s.prefill(ids); mx.synchronize()                         # warm chunk: kernel JIT and lazy weight prep stay outside the capture
    for b in blocks:
        setattr(be, b, wrap(b, orig[b]))
    if snap is not None:
        s.restore(snap)
    t0 = time.perf_counter()
    s.prefill(ids); mx.synchronize()
    wall = (time.perf_counter() - t0) * 1e3
    for b in blocks:
        setattr(be, b, orig[b])
    n = len(calls)
    if not n:
        sys.exit(f"no moe_* call with {a.T} rows captured (blocks {blocks})")
    pick = []
    for tok in a.layers.split(","):
        i = {"mid": n // 2, "last": n - 1}.get(tok, None)
        i = int(tok) if i is None else i
        if 0 <= i < n and i not in pick:
            pick.append(i)
    out = {"model": a.model, "T": a.T, "blocks": blocks, "calls": n, "fenced_sum_ms": round(sum(fenced.values()), 2), "chunk_wall_fenced_ms": round(wall, 1),
           "F": F, "peak_tf": a.peak, "layers": []}
    print(f"# {os.path.basename(a.model.rstrip('/'))}: {n} moe calls ({blocks}), fenced op sum {sum(fenced.values()):.1f} ms of chunk {wall:.0f} ms (fenced)", flush=True)
    lay = collections.Counter()
    for _, args_, kw_ in calls:                                   # PackedExperts stacks: stored bytes resident, or rebuilt from the tiles at every call
        for v in list(kw_.values()) + list(args_):
            if hasattr(v, "tiles") and hasattr(v, "q"):
                lay[("tiles" if v.tiles is not None else "no-tiles") + ("+stored" if v.q is not None else "+rebuild")] += 1
    if lay:
        print(f"# weight layouts over the calls: {dict(lay)}", flush=True)
    from kyojin_core.ext.mlx import flags as FL
    import importlib

    def arm_apply(spec):
        undo = []
        for item in [t for t in spec.split(",") if t and t != "base"]:
            k, v = item.split("=", 1)
            if "." in k:
                mod, attr = k.rsplit(".", 1)
                m = importlib.import_module("kyojin_core.ext.mlx." + mod)
                old = getattr(m, attr)
                setattr(m, attr, type(old)(int(v)) if isinstance(old, (bool, int)) else type(old)(v))
                undo.append(lambda m=m, attr=attr, old=old: setattr(m, attr, old))
            else:
                old = FL.value(k)
                FL.set(k, v)
                undo.append(lambda k=k, old=old: FL.set(k, old))
        return undo

    def run(fn, args, kw):
        r = fn(*args, **kw)
        r = r[0] if isinstance(r, (tuple, list)) else r
        mx.eval(r)
        return r

    import numpy as np
    for i in pick:
        c = np.bincount(np.array(calls[i][1][1]).reshape(-1), minlength=1)
        modes = sorted({getattr(v, "mode", "") for v in calls[i][2].values() if hasattr(v, "mode")})
        print(f"# call {i}: rows/expert mean {c[c > 0].mean():.0f} max {c.max()} active {(c > 0).sum()}; x {calls[i][1][0].dtype}; weights {modes or '-'}", flush=True)
    ref = {}
    for spec in a.arms.split(";"):
        undo = arm_apply(spec)
        rows = []
        try:
            for i in pick:
                name, args, kw = calls[i]
                x, sel = args[0], args[1]
                H, k = HL or int(x.shape[-1]), int(sel.shape[-1])
                fl = 2.0 * a.T * k * 3 * H * F
                fn = orig[name]
                ts = []
                for it in range(a.iters + 1):
                    mx.synchronize(); t = time.perf_counter()
                    r = run(fn, args, kw)
                    mx.synchronize()
                    if it:
                        ts.append((time.perf_counter() - t) * 1e3)
                diff = None
                if i in ref:
                    diff = float(mx.max(mx.abs(r.astype(mx.float32) - ref[i])).item())
                else:
                    ref[i] = r.astype(mx.float32)
                ms = statistics.median(ts)
                tf = fl / ms / 1e9
                row = {"arm": spec, "call": i, "block": name, "H": H, "F": F, "k": k, "ms": round(ms, 3), "min_ms": round(min(ts), 3), "tflops": round(tf, 1),
                       "pct_peak": round(100 * tf / a.peak, 1), "floor_ms": round(fl / a.peak / 1e9, 3), "maxdiff": diff}
                rows.append(row)
                print(json.dumps(row), flush=True)
        finally:
            for u in reversed(undo):
                u()
        est = statistics.mean(r_["ms"] for r_ in rows) * n
        out["layers"] += rows
        out.setdefault("arms", {})[spec] = round(est, 1)
        print(f"# arm {spec}: replay mean x {n} calls = {est:.0f} ms; floor = {rows[0]['floor_ms'] * n:.0f} ms at {a.peak} TF", flush=True)
    if a.sweep:                                                   # every captured call once, in chunk order (each layer's weights cold, as in the chunk)
        tot = 0.0
        for rnd in range(2):
            tot = 0.0
            for name, args, kw in calls:
                mx.synchronize(); t = time.perf_counter()
                run(orig[name], args, kw)
                mx.synchronize()
                tot += (time.perf_counter() - t) * 1e3
            print(f"# sweep round {rnd}: {n} calls in chunk order, fenced each, sum {tot:.0f} ms", flush=True)
        out["sweep_ms"] = round(tot, 1)
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
