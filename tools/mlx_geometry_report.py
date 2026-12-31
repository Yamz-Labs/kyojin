#!/usr/bin/env python3
"""The geometry of a checkpoint (read from its config.json) and which of the hand-written Metal fused paths cover it (`modeldesc.KERNEL`):
False = the stock op runs, so the speed a new model loses is visible before it runs.
Usage: mlx_geometry_report.py [CONFIG.json]"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kyojin_core.ext.mlx.modeldesc import KERNEL  # noqa: E402


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config") or cfg


# ------------------------------------------------------------------------------------------------------------------ geometry
@dataclass(frozen=True)
class Geometry:
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    rope_dims: int                        # qk_rope_head_dim (0 = none)
    hc_mult: int                          # hyper-connection streams (0 = none)
    n_mix: int                            # mixes per token of a hyper-connection: (2 + hc) * hc  (hc = 4 -> 24)
    o_groups: int                         # grouped output projection (wo_a) groups (0 = plain wo)
    index_heads: int                      # sparse-attention indexer (0 = none)
    index_dim: int
    experts: int                          # routed experts (0 = dense)
    topk: int
    moe_layers: int
    window: int                           # sliding window (0 = none)
    kv_layers: int                        # layers with a growing KV cache
    compress_ratios: tuple = field(default_factory=tuple)
    mtp_layers: int = 0


def _first(t: dict, *names, default=0):
    for n in names:
        v = t.get(n)
        if v is not None:
            return v
    return default


def geometry(cfg: dict) -> Geometry:
    """Numbers of this checkpoint from its config.json (or text_config). Same keys the model code reads (ced._g, dspark, mini_ds41.CFG)."""
    t = text_config(cfg)
    n = int(t["num_hidden_layers"])
    heads = int(t["num_attention_heads"])
    hidden = int(t["hidden_size"])
    hc = int(_first(t, "hc_mult", default=0) or 0)
    experts = int(_first(t, "n_routed_experts", "num_experts", "num_local_experts", default=0) or 0)
    dense_first = int(_first(t, "first_k_dense_replace", default=0) or 0) if experts else 0
    ratios = tuple(int(r) for r in (t.get("compress_ratios") or ())[:n])
    lt = t.get("layer_types")
    if lt:
        kvl = sum(1 for x in lt if x in ("full_attention", "attention"))
    elif t.get("full_attention_interval"):
        kvl = n // int(t["full_attention_interval"])
    else:
        kvl = n
    return Geometry(
        layers=n, hidden=hidden, heads=heads, kv_heads=int(t.get("num_key_value_heads") or heads),
        head_dim=int(t.get("head_dim") or hidden // heads), rope_dims=int(_first(t, "qk_rope_head_dim", "rope_head_dim", default=0) or 0),
        hc_mult=hc, n_mix=(2 + hc) * hc, o_groups=int(_first(t, "o_groups", default=0) or 0),
        index_heads=int(_first(t, "index_n_heads", default=0) or 0), index_dim=int(_first(t, "index_head_dim", default=0) or 0),
        experts=experts, topk=int(_first(t, "num_experts_per_tok", default=0) or 0), moe_layers=(n - dense_first) if experts else 0,
        window=int(_first(t, "sliding_window", default=0) or 0), kv_layers=kvl, compress_ratios=ratios,
        mtp_layers=int(_first(t, "mtp_num_hidden_layers", "num_nextn_predict_layers", default=0) or 0))


def fast_paths(g: Geometry) -> dict:
    """{path: (applies, why)}: which fused paths cover this geometry. False = the stock op runs (the speed a new model loses)."""
    def need(ok, msg):
        return bool(ok), ("ok" if ok else msg)
    hc = g.hc_mult
    hid = g.hidden % KERNEL.HIDDEN_MULT == 0
    return {
        "hc_block_decode (decstage, fuse.mixvec, fuse_layer.fold)": need(
            hc == KERNEL.HC and hid, f"hc_mult={hc} (kernels are written for {KERNEL.HC}) / hidden % {KERNEL.HIDDEN_MULT} = {g.hidden % KERNEL.HIDDEN_MULT}"),
        "hc_stage (suglue)": need(hc == KERNEL.HC and hid and g.hidden >= KERNEL.STAGE_MIN_HIDDEN,
                                  f"hc_mult={hc}, hidden={g.hidden} (needs {KERNEL.HC}, a multiple of {KERNEL.HIDDEN_MULT}, >= {KERNEL.STAGE_MIN_HIDDEN})"),
        "hc_mix_prefill (mhc_prefill)": need(hc == KERNEL.HC and g.n_mix == KERNEL.MIXES and (hc * g.hidden) % 256 == 0,
                                             f"hc_mult={hc}, mixes={g.n_mix} (kernel: {KERNEL.HC} streams, {KERNEL.MIXES} mixes)"),
        "hc_pre_norm_prefill (pf_glue.pre_norm_fq)": need(hc == KERNEL.HC and g.hidden == KERNEL.PF_NORM_HIDDEN,
                                                          f"hc_mult={hc}, hidden={g.hidden} (kernel: {KERNEL.HC} streams, hidden exactly {KERNEL.PF_NORM_HIDDEN})"),
        "attn_rope_kv_chain (dsv4_core, fuse_attn, pf_glue)": need(
            g.head_dim == KERNEL.HEAD_DIM and g.rope_dims == KERNEL.ROPE_DIMS,
            f"head_dim={g.head_dim}, rope_dims={g.rope_dims} (kernels: {KERNEL.HEAD_DIM} / {KERNEL.ROPE_DIMS})"),
        "wo_a_grouped_prefill (pf_glue)": need(g.o_groups == KERNEL.O_GROUPS and g.head_dim == KERNEL.HEAD_DIM,
                                               f"o_groups={g.o_groups}, head_dim={g.head_dim} (kernel: {KERNEL.O_GROUPS} groups of {KERNEL.HEAD_DIM})"),
        "indexer_score (pf_idx_scores)": need(g.index_heads == KERNEL.IDX_HEADS and g.index_dim == KERNEL.IDX_DIM,
                                                     f"index heads/dim {g.index_heads}/{g.index_dim} (kernel: {KERNEL.IDX_HEADS}/{KERNEL.IDX_DIM})"),
        "rows_router (decrows)": need(g.experts == 0 or (g.experts <= 1024 and 1 <= g.topk <= 32 and g.topk < g.experts),
                                      f"experts={g.experts}, topk={g.topk} (router: experts <= 1024, 1 <= topk <= 32)"),
    }


def report(cfg: dict) -> str:
    g = geometry(cfg)
    lines = [f"geometry: {g}"]
    for k, (ok, why) in fast_paths(g).items():
        lines.append(f"  {'covered ' if ok else 'FALLBACK'} {k}: {why}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(json.load(open(sys.argv[1] if len(sys.argv) > 1 else "config.json"))))
