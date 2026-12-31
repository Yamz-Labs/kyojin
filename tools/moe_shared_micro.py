"""Micro-bench of the CUDA decode launch fusions on one real layer of a pack (real weights, the backend's own op path, rows T = 1..8):
  moe   the moe_shared span (routed experts + shared expert [+ scalar gate] + add): per-block nodes vs the fused coop epilogue
        (graph/moe_shared.py); maxabs / rel L2 of the fused output vs the per-block one, us per layer and kernels per layer, each variant
        captured in a CUDA graph and replayed (what the served decode step does).
  sib   every sibling set of the layer (linear_merge_plan.ROLES_GDN: q/k/v, dense gate/up, gdn qkv/z): own launches vs one sliced exl3_mgemm.
No model names: the first layer holding each pattern / sibling set is taken. Weights load lazily (one layer, < 1 GB of VRAM).
usage: python tools/moe_shared_micro.py PACK [--rows 1,2,4,8] [--reps 200] [--json out.json]"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _graph_time(fn, reps):
    """us per call of fn captured in a CUDA graph, and kernels per call (profiler over 3 replays)"""
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    us = e0.elapsed_time(e1) / reps * 1e3
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
    nk = sum(1 for ev in prof.events() if ev.device_type.name == "CUDA") / 3
    return us, nk, out, g


def _cmp(a, b):
    a, b = a.float(), b.float()
    return float((a - b).abs().max()), float((a - b).norm() / b.norm().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--rows", default="1,2,4,8")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import torch
    from kyojin_core.backends import linear_merge as LMC
    from kyojin_core.graph import linear_merge_plan as LP
    from kyojin_core.ext import load_ext
    from kyojin_core.graph.exec import run_node
    from kyojin_core.graph.program import Span, compile_program
    from kyojin_core.graph.spec import Graph
    from kyojin_core.server.graph_engine import load_pack

    pk = load_pack(a.pack, "cuda", None)
    be, W, g = pk.backend, pk.weights, pk.graph
    torch.manual_seed(0)
    res = {"pack": a.pack, "moe": {}, "sib": {}}
    rows = [int(r) for r in a.rows.split(",") if r]
    prog = compile_program(g, be.fused_patterns())
    span = next((s for s in prog.steps if isinstance(s, Span) and s.pattern.startswith("moe_shared")), None)

    if span is not None:
        ex = span.nodes[0]
        route = next(n for n in g.nodes if n.block == "moe_route" and set(n.outs) == set(ex.ins[1:]))
        lay = [route] + list(span.nodes)
        sub = Graph(g.model_type, g.config, (ex.ins[0],), tuple(span.outs), lay)
        LMC.plan_graph(sub, W, be, sliced=True)                                   # the layer's sibling groups (shared gate / up), as plan_weights does
        H = int(W(ex.weights["down"]).shape[-2]) if hasattr(W(ex.weights["down"]), "shape") else None
        res["moe"]["pattern"] = span.pattern
        res["moe"]["layer_nodes"] = [n.block for n in lay]
        for R in rows:
            x = torch.randn(R, H, device="cuda", dtype=torch.float32)
            vals = {ex.ins[0]: x}
            run_node(be, route, vals, W, {})
            sel, wts = vals[ex.ins[1]], vals[ex.ins[2]]

            def per_block():
                loc = dict(vals)
                for n in span.nodes:
                    run_node(be, n, loc, W, {})
                return loc[span.outs[0]]

            def fused():
                o = span.fn(be, span, dict(vals), W, {})
                if o is None:
                    raise RuntimeError("moe_shared span refused")
                return o[span.outs[0]]

            def route_only():
                loc = {ex.ins[0]: x}
                run_node(be, route, loc, W, {})
                return loc[ex.ins[2]]

            us_b, nk_b, out_b, gb = _graph_time(per_block, a.reps)
            us_f, nk_f, out_f, gf = _graph_time(fused, a.reps)
            us_r, nk_r, _, gr = _graph_time(route_only, a.reps)
            mx, rel = _cmp(out_f, out_b)
            res["moe"][R] = {"per_block_us": round(us_b, 1), "per_block_kernels": nk_b, "fused_us": round(us_f, 1), "fused_kernels": nk_f,
                             "route_us": round(us_r, 1), "route_kernels": nk_r, "maxabs": mx, "rel_l2": rel, "out_absmax": float(out_b.abs().max())}
            print(f"moe R={R}: per-block {us_b:.1f} us {nk_b:.0f} k | fused {us_f:.1f} us {nk_f:.0f} k | route {us_r:.1f} us {nk_r:.0f} k | "
                  f"maxabs {mx:.3e} rel {rel:.3e} (|out| {float(out_b.abs().max()):.2f})", flush=True)
            del gb, gf, gr

    sets = LP.sibling_sets(g, roles=LP.ROLES_GDN)
    seen_kinds = set()
    for names in sets:
        ws = [W(n) for n in names]
        if not all(getattr(w, "fmt", None) == "exl3" for w in ws):
            continue
        kind = tuple(tuple(w.shape) for w in ws)
        if kind in seen_kinds:
            continue
        seen_kinds.add(kind)
        from kyojin_core.backends import exl3_kernels as EK
        from kyojin_core.graph.linear_merge_run import LaunchGroup
        from kyojin_core.graph.ops import get_ops
        ops = [EK._op(be, w) for w in ws]
        K = int(ws[0].shape[-1])
        res["sib"][str(names)] = {"shapes": kind}
        for R in rows:
            x = torch.randn(R, K, device="cuda", dtype=torch.float16)
            st = EK._state(be)
            for o in ops:
                o.group = None
            us_s, nk_s, outs_s, g1 = _graph_time(lambda: [o(x, st) for o in ops], a.reps)
            plan = LMC.sliced_plan([o.inner for o in ops], torch.device("cuda"), load_ext())
            if plan is None:
                res["sib"][str(names)][R] = {"own_us": round(us_s, 1), "own_kernels": nk_s, "merged": None}
                print(f"sib {names} R={R}: own {us_s:.1f} us {nk_s:.0f} k | no sliced plan", flush=True)
                continue
            plan["pays"] = {1: True, "rows": True}                               # time the launch whatever the shape rule says
            launch = LMC.SlicedLaunch(plan, load_ext(), torch.device("cuda"))
            launch._buffers(R)
            grp = LaunchGroup(ops, launch, get_ops("torch"), LMC.STATS)
            for o in ops:
                o.group = grp
            us_m, nk_m, outs_m, g2 = _graph_time(lambda: [o(x, st) for o in ops], a.reps)
            mx = max(_cmp(p, q)[0] for p, q in zip(outs_m, outs_s))
            rel = max(_cmp(p, q)[1] for p, q in zip(outs_m, outs_s))
            for o in ops:
                o.group = None
            res["sib"][str(names)][R] = {"own_us": round(us_s, 1), "own_kernels": nk_s, "merged_us": round(us_m, 1), "merged_kernels": nk_m,
                                         "maxabs": mx, "rel_l2": rel, "pays_1row": LMC.shape_pays([o.inner for o in ops])[1]}
            print(f"sib {names} R={R}: own {us_s:.1f} us {nk_s:.0f} k | merged {us_m:.1f} us {nk_m:.0f} k | maxabs {mx:.3e} rel {rel:.3e}", flush=True)
            del g1, g2
    res["max_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print(f"VRAM max_alloc {res['max_alloc_mib']} MiB", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == "__main__":
    main()
