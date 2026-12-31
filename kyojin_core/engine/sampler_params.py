# SPDX-License-Identifier: MIT
"""Neutral (no framework import) view of a request's sampling config for a device-side batch sampler."""
from __future__ import annotations

import functools
import os


def law(sp):
    """the sampling law of a request, defaults resolved: (temperature >= 1e-5, top_p (1 = off), top_k (0 = off), min_p (0 = off))"""
    return _law(getattr(sp, "temperature", None), getattr(sp, "top_p", None), getattr(sp, "top_k", None), getattr(sp, "min_p", None))


@functools.lru_cache(maxsize=1024)
def _law(temperature, top_p, top_k, min_p) -> tuple:
    """law() of the four values, remembered: every sampled lane asks for it twice per round and a request never changes them"""
    return (1.0 if temperature is None else max(float(temperature), 1e-5), 1.0 if top_p is None else float(top_p), 0 if top_k is None else int(top_k),
            0.0 if min_p is None else max(float(min_p), 0.0))


def device_params(sp):
    """-> (temperature, top_p, top_k, min_p) when a device sampler can draw this request's token from the plain logits row, else None
    (grammar / constraint, penalties or a ban list need host state). A greedy request (sp None) is (0, 1, 0, 0).
    The one rule of device eligibility: engine/pick.py reads it for every backend."""
    if sp is None:
        return (0.0, 1.0, 0, 0.0)
    if sp.constraint is not None or sp.penalized:
        return None
    if sp.temperature <= 0.0:
        return (0.0, 1.0, 0, 0.0)
    return law(sp)


def lane_seed(sp) -> int:
    """the 32-bit stream id of a request: its seed (same seed -> same tokens) or a fresh random one"""
    if sp.seed is not None:
        return int(sp.seed) & 0xFFFFFFFF
    return int.from_bytes(os.urandom(4), "little")
