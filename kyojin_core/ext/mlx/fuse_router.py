# SPDX-License-Identifier: MIT
"""DS4.1-style router (sqrt(softplus) score + selection bias, top-k, optional renorm, routed scale): the gate GEMV and the selection.

Decode / verify rows: rowinv.rowdot (logits = x @ gate.T, fp32, one threadgroup per expert) then fuse.router_select (one threadgroup per row): two launches,
V1's default path. A one-launch fusion (the last threadgroup of a row group selects, arrival counters zero-filled per call) gave the same bits but was
slower on the M5 Ultra (ds41 gate, chained: 1 row 29.3 vs 26.0 us, 4 rows 52.6 vs 28.6 us): removed.
Prompt chunks (>= PF_GEMM_MIN rows): one fp32 GEMM for the logits, then the same router_select."""
from __future__ import annotations

import mlx.core as mx

from . import fuse as F
from . import rowinv as RI


def route_ref(x: mx.array, weight: mx.array, bias: mx.array, top_k: int, norm: bool, scale: float):
    """Decode / verify rows: rowdot + router_select (Metal, 2 launches). x [R, K] (fp16 / bf16), weight [E, K] (fp32 or its narrow copy)."""
    return F.router_select(RI.rowdot(x, weight), bias, top_k, norm, scale)


PF_GEMM_MIN = 64        # prompt rows from which the gate logits come from one fp32 GEMM (0 = never; 64 = kyojin-mac prompt path)


def route_gemm_ok(x: mx.array, weight: mx.array) -> bool:
    """A prompt chunk: rowdot splits it into ceil(R / ROWDOT_MAX) GEMV launches (256 per layer at 2048 rows); one fp32 GEMM is the kyojin-mac prompt path."""
    return bool(PF_GEMM_MIN and x.ndim == 2 and x.shape[0] >= PF_GEMM_MIN and weight.ndim == 2 and weight.shape[1] == x.shape[1])


_W32: dict = {}                                                     # id(weight) -> (weight, its fp32 copy): one gate matrix per MoE layer, converted once (the entry keeps the key's array alive)


def gate_f32(weight: mx.array) -> mx.array:
    if weight.dtype == mx.float32:
        return weight
    hit = _W32.get(id(weight))
    if hit is None or hit[0] is not weight:
        hit = _W32[id(weight)] = (weight, weight.astype(mx.float32))
    return hit[1]


def route_gemm(x: mx.array, weight: mx.array, bias: mx.array, top_k: int, norm: bool, scale: float):
    """Prompt rows: logits = x.f32 @ gate.f32.T (one GEMM, fp32 accumulation: what kyojin-mac rows._router_sqrtsoftplus_impl runs for a prompt), then the
    same router_select. Not bitwise the rowdot logits (another reduction order); the selection and the weights are the stock sequence."""
    return F.router_select(x.astype(mx.float32) @ gate_f32(weight).T, bias, top_k, norm, scale)
