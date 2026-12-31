# SPDX-License-Identifier: MIT
"""Backend-neutral MLA-DSA config, RoPE/index table planning, chunk compression
layout, and session-group partitioning helpers.

Zero torch / mlx imports."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kyojin_core.weights.ids.traits import rope_type


def build_index_cos_sin_np(
    length: int,
    rope_dim: int,
    theta: float,
    yarn: tuple[float, float, float, float | int],
    yarn_ramp_fn: Callable[[int, float, float, float, float | int], tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 (cos, sin) index RoPE tables of shape [length, rope_dim // 2]."""
    dims = rope_dim
    powers = np.array([theta ** (i / dims) for i in range(0, dims, 2)], dtype=np.float32)
    inv_freq = 1.0 / powers
    factor, beta_fast, beta_slow, orig_len = yarn
    if orig_len > 0:
        low, span = yarn_ramp_fn(dims, theta, beta_fast, beta_slow, orig_len)
        ramp = (np.arange(dims // 2, dtype=np.float32) - low) / span
        smooth = 1 - np.clip(ramp, 0, 1)
        inv_freq = inv_freq / factor * (1 - smooth) + inv_freq * smooth
    freqs = (np.arange(length, dtype=np.float32)[:, None] * inv_freq[None, :]).astype(np.float64)
    return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)


def index_table_cap(length: int, min_cap: int = 4096) -> int:
    """Power-of-two capacity bucket (>= min_cap) for cached index RoPE tables."""
    return max(min_cap, 1 << (max(1, int(length)) - 1).bit_length())


def lookup_or_store_index_table(
    tables: dict[tuple[Any, ...], tuple[Any, Any]],
    length: int,
    rope_dim: int,
    theta: float,
    yarn: tuple[Any, ...],
    build_fn: Callable[[int, int, float, tuple[Any, ...]], tuple[Any, Any]],
    keep_per_family: int = 2,
) -> tuple[Any, Any]:
    """Power-of-two cached (cos, sin) lookup with family reuse and eviction to
    `keep_per_family` latest capacities."""
    cap = index_table_cap(length)
    key = (cap, rope_dim, theta, yarn)
    hit = tables.get(key)
    if hit is None:
        big = [k for k in tables if k[1:] == key[1:] and k[0] > cap]
        if big:
            return tables[min(big)]
        hit = tables[key] = build_fn(cap, rope_dim, theta, yarn)
        fam = sorted(k[0] for k in tables if k[1:] == key[1:])
        for c in fam[:-keep_per_family]:
            tables.pop((c,) + key[1:], None)
    return hit


def rope_inv_freqs_np(dims: int, base: float, scaling_config: dict[str, Any] | None = None) -> np.ndarray:
    """Compute float32 YaRN-adjusted RoPE periods (`1.0 / inv_freq`) of shape [dims // 2]."""
    inv_freq = 1.0 / (base ** (np.arange(0, dims, 2, dtype=np.float32) / dims))
    if rope_type(scaling_config) == "yarn":
        assert scaling_config is not None
        factor = scaling_config["factor"]
        orig = scaling_config["original_max_position_embeddings"]
        bf = scaling_config.get("beta_fast", 32)
        bs = scaling_config.get("beta_slow", 1)
        cdim = lambda nr: dims * math.log(orig / (nr * 2 * math.pi)) / (2 * math.log(base))  # noqa: E731
        low = max(math.floor(cdim(bf)), 0)
        high = min(math.ceil(cdim(bs)), dims - 1)
        if low == high:
            high += 0.001
        ramp = (np.arange(dims // 2, dtype=np.float32) - low) / (high - low)
        smooth = 1 - np.clip(ramp, 0, 1)
        inv_freq = inv_freq / factor * (1 - smooth) + inv_freq * smooth
    return (1.0 / inv_freq).astype(np.float32)


def lane_groups(n: int, cap: int, onegroup_min: int | None = None) -> list[tuple[int, int]]:
    """Balanced groups of at most `cap` sessions for batched decode attention.
    At `n >= onegroup_min` (default `4 * cap`),
    returns a single group `[(0, n)]` to avoid re-reading weights across 4+ groups."""
    cap = max(1, int(cap))
    if onegroup_min is None:
        onegroup_min = 4 * cap
    if n >= onegroup_min:
        return [(0, n)]
    k = -(-n // cap)
    size = -(-n // k)
    return [(a, min(a + size, n)) for a in range(0, n, size)]


def build_idx_pool_table(lens: list[int] | tuple[int, ...]) -> list[list[int]]:
    """Build `[offset, len, offset, 0]` table rows for pooled indexer scoring."""
    rows: list[list[int]] = []
    off = 0
    for ln in lens:
        rows.append([off, ln, off, 0])
        off += ln
    return rows


def build_kv_pool_table(plens: list[int] | tuple[int, ...], offsets: list[int] | tuple[int, ...]) -> list[list[int]]:
    """Build `[pool_offset, pool_len, session_idx, kv_offset]` rows for pooled KV kernels."""
    rows: list[list[int]] = []
    poff = 0
    for i, ln in enumerate(plens):
        rows.append([poff, ln, i, offsets[i]])
        poff += ln
    return rows


@dataclass(frozen=True)
class MlaDsaLayerConfig:
    """Normalized per-layer MLA-DSA geometry and routing flags."""
    layer_idx: int
    compress_ratio: int
    is_kv_source: bool
    is_index_source: bool
    n_heads: int
    head_dim: int
    o_groups: int
    scale: float
    window_size: int
    rope_dim: int
    eps: float
    compress_theta: float
    rope_theta: float
    scaling: dict[str, Any]
    yarn: tuple[float, float, float, int | float]
    idx_n_heads: int
    idx_head_dim: int
    idx_topk: int
    idx_scale: float
    cand_src: int
    is_cand_src: bool
    uses_cand: bool
    cand_topk_blocks: int
    cand_block_size: int


def parse_mla_dsa_layer_config(cfg: dict[str, Any], layer_idx: int) -> MlaDsaLayerConfig:
    """Parse a raw model `mla_dsa` config dict into an `MlaDsaLayerConfig`."""
    head_dim = int(cfg["head_dim"])
    idx_n_heads = int(cfg["index_n_heads"])
    idx_head_dim = int(cfg["index_head_dim"])
    scaling = cfg.get("rope_scaling") or {}
    cand_src = int(cfg.get("candidate_source_layer_id", -1))
    return MlaDsaLayerConfig(
        layer_idx=layer_idx,
        compress_ratio=int(cfg["compress_ratios"][layer_idx]),
        is_kv_source=layer_idx in set(cfg["kv_source_layer_ids"]),
        is_index_source=layer_idx in set(cfg["index_source_layer_ids"]),
        n_heads=int(cfg["num_attention_heads"]),
        head_dim=head_dim,
        o_groups=int(cfg["o_groups"]),
        scale=head_dim ** -0.5,
        window_size=int(cfg["sliding_window"]),
        rope_dim=int(cfg["qk_rope_head_dim"]),
        eps=float(cfg["rms_norm_eps"]),
        compress_theta=float(cfg["compress_rope_theta"]),
        rope_theta=float(cfg["rope_theta"]),
        scaling=scaling,
        yarn=(
            scaling.get("factor", 1),
            scaling.get("beta_fast", 32),
            scaling.get("beta_slow", 1),
            scaling.get("original_max_position_embeddings", 65536),
        ),
        idx_n_heads=idx_n_heads,
        idx_head_dim=idx_head_dim,
        idx_topk=int(cfg["index_topk"]),
        idx_scale=(idx_head_dim ** -0.5) * (idx_n_heads ** -0.5),
        cand_src=cand_src,
        is_cand_src=(layer_idx == cand_src),
        uses_cand=(0 <= cand_src < layer_idx),
        cand_topk_blocks=int(cfg.get("candidate_topk_blocks", 2048)),
        cand_block_size=int(cfg.get("candidate_block_size", 8)),
    )
