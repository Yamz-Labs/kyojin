# SPDX-License-Identifier: MIT
"""Backend-neutral nextn-MTP and mHC-DSpark metadata detection and drafter helpers.

Zero torch / mlx imports."""
from __future__ import annotations

from typing import Any


def mtp_layer_idx(cfg: dict[str, Any]) -> int | None:
    """Layer index of the trunk's `blk.{n}.nextn` MTP layer, or None when the config declares none."""
    nextn = int(cfg.get("nextn_predict_layers", 0) or 0)
    bc = int(cfg.get("block_count", 0) or 0)
    if nextn < 1 or bc <= nextn:
        return None
    return bc - nextn


def nextn_names(n: int) -> dict[str, str]:
    """role -> tensor name of a `blk.{n}.nextn` layer's input and output parts, all of them required"""
    return {k: f"blk.{n}.nextn.{k}.weight" for k in ("eh_proj", "enorm", "hnorm", "shared_head_norm")}


def nextn_layer(cfg: dict[str, Any], has) -> int | None:
    """the index of the trunk's nextn MTP layer when has(name) holds for every one of its required tensors, else None"""
    n = mtp_layer_idx(cfg)
    return n if n is not None and all(has(nm) for nm in nextn_names(n).values()) else None


def mhc_dspark_tap_names(cfg: dict[str, Any]) -> tuple[str, ...]:
    """DSpark taps: mean over hc streams of the INPUT to each `dspark_target_layer_ids` layer."""
    tc = cfg.get("text_config", cfg)
    ids = tc.get("dspark_target_layer_ids") or ()
    return tuple((f"l{int(i) - 1}.out" if int(i) > 0 else "x0") for i in ids)


def mtp_stage_count(W: Any) -> int:
    """Count contiguous `mtp.{s}.attn.q_a.weight` stages in `W`."""
    s = 0
    while f"mtp.{s}.attn.q_a.weight" in W:
        s += 1
    return s


def find_mtp_key(W: Any, suffix: str, n_stages: int) -> str | None:
    """Return the first `mtp.{s}.{suffix}` key present in `W` (checking 0 and last stage first)."""
    for s in (0, n_stages - 1, *range(n_stages)):
        if 0 <= s < n_stages:
            k = f"mtp.{s}.{suffix}"
            if k in W:
                return k
    return None


def has_mhc_dspark(cfg: dict[str, Any], W: Any) -> bool:
    """True when `cfg` and `W` describe a valid mHC DSpark block head."""
    tc = cfg.get("text_config", cfg)
    if not tc.get("dspark_block_size") or not tc.get("dspark_target_layer_ids"):
        return False
    ns = mtp_stage_count(W)
    if ns <= 0:
        return False
    return (
        find_mtp_key(W, "main_proj.weight", ns) is not None
        and find_mtp_key(W, "markov_head.embed.weight", ns) is not None
    )
