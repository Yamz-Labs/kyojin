"""Cache budget + allocation plan of the hybrid HCA (window + pool) / MLA (latent) attention for a given context. No model name: every number comes from the
config keys (compress_ratios, sliding_window, head_dim, hybrid_mla_*). `python -m kyojin_core.engine.hybrid_cache_plan config.json 1048576` prints the table.
alloc() creates the buffers in the layout AttnKernels keeps in its per-layer state dicts (HCA: ring / pool / px / n / np; MLA: k / n)."""
from __future__ import annotations

import json
import sys


def layers(cfg):
    """[(index, kind, ratio)]: ratio > 0 -> HCA (window + one pool row per `ratio` tokens), ratio <= 0 -> MLA latent layer (all rows)"""
    return [(i, "hca" if r > 0 else "mla", r) for i, r in enumerate(cfg["compress_ratios"])]


def budget(cfg, ctx, kv_bytes=2, idx_bytes=1, px_bytes=4):
    hd, W = int(cfg["head_dim"]), int(cfg["sliding_window"])
    R, P, D = int(cfg["hybrid_mla_kv_lora_rank"]), int(cfg["hybrid_mla_qk_rope_head_dim"]), int(cfg["hidden_size"])
    ih = int(cfg.get("index_head_dim", 0))
    L = layers(cfg)
    hca = [x for x in L if x[1] == "hca"]
    mla = [x for x in L if x[1] == "mla"]
    ring = (W - 1) * hd * kv_bytes
    pool = sum((ctx // r + 8) * hd * kv_bytes for _, _, r in hca)
    px = sum((r - 1) * D * px_bytes for _, _, r in hca)          # pending x rows of an unfinished block (keeping projected rows instead: 2 * hd * 4 B each)
    lat = len(mla) * (ctx + 1) * (R + P) * kv_bytes
    idx = len(mla) * (ctx + 1) * ih * idx_bytes                  # DSA indexer keys (fp8), only read when the top-k selector is on
    by = {"hca_ring_per_layer": ring, "hca_ring_total": ring * len(hca), "hca_pool_total": pool, "hca_pending_x_total": px,
          "mla_latent_per_layer": (ctx + 1) * (R + P) * kv_bytes, "mla_latent_total": lat, "dsa_indexer_total": idx}
    return {"ctx": ctx, "n_hca": len(hca), "n_mla": len(mla), "bytes": by, "total_bytes": ring * len(hca) + pool + px + lat + idx}


def alloc(cfg, ctx, empty):
    """the planned buffers; `empty(shape, wide)` = an uninitialised device array (wide: fp32 pending rows, else the 16-bit KV dtype)"""
    hd, W = int(cfg["head_dim"]), int(cfg["sliding_window"])
    R, P, D = int(cfg["hybrid_mla_kv_lora_rank"]), int(cfg["hybrid_mla_qk_rope_head_dim"]), int(cfg["hidden_size"])
    st = {}
    for i, kind, r in layers(cfg):
        if kind == "hca":
            st[i] = dict(ring=empty((W - 1, hd), False), n=0, px=empty((0, D), True), pool=empty((ctx // r + 8, hd), False), np=0)
        else:
            st[i] = dict(k=empty((ctx + 1, R + P), False), n=0)
    return st


if __name__ == "__main__":
    c = json.load(open(sys.argv[1]))
    c = c.get("text_config", c)
    ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 20
    for kb, name in ((2, "16-bit latent"), (1, "8-bit latent (approx)")):
        b = budget(c, ctx, kv_bytes=kb)
        print(name, json.dumps({k: round(v / 2**30, 3) for k, v in b["bytes"].items()}), "total GiB", round(b["total_bytes"] / 2**30, 2))
