"""Static decode-step census of a pack's Graph (CPU only, tensor headers only; same graph path as tools/op_floors.py).

  python tools/decode_census.py PACK [--json]

Counts graph nodes per decode step by block and by class (gemv / attn / moe / glue), then the glue nodes a generic
GEMV prologue / epilogue fusion and a fused MoE-decode op (route -> experts -> combine) would remove, and the
(megakernel coverage removed; archived on v22-megakernel). Graph nodes are not device kernels (one node can launch several, a compiled
MLX step merges some): read the counts as the fusion target per step, the measured kernels/step come from a trace.

Fusion rules (pure graph mechanism, no model names):
  prologue  a norm-like node whose every consumer is a GEMV (linear / group_linear / lm_head / dense_mlp), moe_route or experts
  epilogue  an elementwise node (add, sigmoid_gate, pos_scale, rope, casts) with one input produced by a GEMV / MoE
            node that has no other consumer
  moe       moe_route + its moe_experts consumer = one fused MoE-decode op (the route node is removed)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

GEMV = {"linear", "group_linear", "lm_head", "dense_mlp"}
MOE = {"moe_experts", "moe_latent"}
ROUTE = {"moe_route"}
PROLOGUE_KEYS = ("rmsnorm", "layernorm", "head_norm", "pre_norm", "rms_cat")
EPILOGUE_KEYS = ("add", "sigmoid_gate", "pos_scale", "rope", "cast", "mul", "silu", "gelu", "scale")


def klass(block: str) -> str:
    b = block.lower()
    if b in GEMV:
        return "gemv"
    if b in MOE or b in ROUTE:
        return "moe"
    if b.startswith("attn") or b in ("gdn", "kda", "short_conv", "gated_short_conv") or "dsa" in b or "indexer" in b:
        return "attn"
    if b == "embed":
        return "embed"
    return "glue"


def census(g) -> dict:
    nodes = g.nodes
    prod = {}
    cons = collections.defaultdict(list)
    for n in nodes:
        for o in n.outs:
            prod[o] = n
        for i in n.ins:
            cons[i].append(n)
    by_block = collections.Counter(n.block for n in nodes)
    by_class = collections.Counter(klass(n.block) for n in nodes)
    pro, epi, moe_fused = set(), set(), set()
    for n in nodes:
        b = n.block.lower()
        if klass(b) != "glue":
            if b in ROUTE and any(c.block in MOE for o in n.outs for c in cons[o]):
                moe_fused.add(n.id)
            continue
        users = [c for o in n.outs for c in cons[o]]
        if any(k in b for k in PROLOGUE_KEYS) and users and all(c.block in GEMV or c.block in ROUTE or c.block in MOE for c in users):
            pro.add(n.id)
            continue
        if any(k in b for k in EPILOGUE_KEYS):
            for i in n.ins:
                p = prod.get(i)
                if p is not None and (p.block in GEMV or p.block in MOE) and len(cons[i]) == 1:
                    epi.add(n.id)
                    break
    glue = by_class["glue"]
    removed = len(pro) + len(epi) + len(moe_fused)
    out = {
        "nodes": len(nodes),
        "by_class": dict(by_class),
        "glue_top": dict(collections.Counter(n.block for n in nodes if klass(n.block) == "glue").most_common(12)),
        "fuse_prologue": len(pro),
        "fuse_epilogue": len(epi),
        "fuse_moe_route": len(moe_fused),
        "nodes_after_fusion": len(nodes) - removed,
        "glue_after_fusion": glue - len(pro) - len(epi),
        "by_block": dict(by_block.most_common()),
    }
    return out


def load_graph(pack: str):
    os.environ.setdefault("KYOJIN_MAC_SPEC", "0")
    from kyojin_core.server.mlx_meta import load_meta, _BUILDER_ALIAS
    from kyojin_core.weights.names import family_for
    from kyojin_core.weights.mlx_pack import MlxPackWeights
    from kyojin_core.graph import builders
    meta = load_meta(pack)
    cfg = meta.cfg
    mt = cfg.get("model_type") or ""
    bcfg = dict(cfg, model_type=_BUILDER_ALIAS[mt]) if mt in _BUILDER_ALIAS else cfg
    W = MlxPackWeights(meta.path, family=family_for(mt))
    return mt, builders.build(bcfg, W.names())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    mt, g = load_graph(a.pack)
    r = dict(pack=a.pack, model_type=mt, **census(g))
    if a.json:
        print(json.dumps(r))
        return 0
    print(f"{mt}: nodes {r['nodes']} {r['by_class']}")
    print(f"  fusion: prologue -{r['fuse_prologue']} epilogue -{r['fuse_epilogue']} moe_route -{r['fuse_moe_route']}"
          f" -> nodes {r['nodes_after_fusion']} glue {r['glue_after_fusion']}")
    print(f"  glue top: {r['glue_top']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
