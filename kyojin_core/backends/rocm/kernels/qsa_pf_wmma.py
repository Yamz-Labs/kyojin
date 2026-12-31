# SPDX-License-Identifier: MIT
"""Gathered sparse GQA prefill on the gfx11 WMMA units (qsa_pf_wmma.hip): each query row attends only its own selected key list (top-k blocks + tail,
one 4-row union tile walk per kv head), so a prefill chunk costs rows x ~2k keys instead of rows x context. The selection travels as `RowIndexAllow`
(token ids per row, -1 padded) from the block-top-k indexer to attn_gqa; every consumer without the kernel gets the same set as a dense mask.
"""
from __future__ import annotations

import ctypes

import torch

from kyojin_core.graph.qsa_allow import KPAD, RowIndexAllow

from . import bind, cached_lib, launch

_LIB = []
_BT = {}


def _bind(lib):
    bind(lib, qsa_pf_launch="PPPPPPIIILIIIFP")


def _lib():
    return cached_lib(_LIB, "libqsa_pf_wmma.so", _bind)


def covers(n_head: int, n_kv: int, head_dim: int, K, device) -> bool:
    if torch.device(device).type != "cuda" or not getattr(torch.version, "hip", None):
        return False
    return (n_kv == 2 and head_dim == 256 and n_head % 2 == 0 and 2 <= n_head // 2 <= 12 and K.dtype == torch.float16 and K.dim() == 3 and K.stride(-1) == 1 and K.stride(1) == head_dim
            and K.data_ptr() % 16 == 0 and _lib() is not None)


def prefill(q16: torch.Tensor, K: torch.Tensor, V: torch.Tensor, allow: RowIndexAllow, scale: float) -> torch.Tensor:
    """q16 [T, H, 256] fp16 (H = 2 * group, group <= 12: the kernel's 12-head group is zero padded), K / V [2, cap, 256] fp16 (rows already
    written), -> [T, H, 256] fp16"""
    T, H = q16.shape[0], q16.shape[1]
    grp = H // 2
    if grp != 12:
        qp = torch.zeros((T, 2, 12, 256), dtype=torch.float16, device=q16.device)
        qp[:, :, :grp] = q16.reshape(T, 2, grp, 256)
        return prefill(qp.reshape(T, 24, 256), K, V, allow, scale)[:, :, :].reshape(T, 2, 12, 256)[:, :, :grp].reshape(T, H, 256)
    idx = allow.idx
    assert idx.shape == (T, KPAD) and idx.is_contiguous() and idx.data_ptr() % 16 == 0 and K.stride() == V.stride() and q16.stride(0) % 8 == 0
    cap = K.shape[1]
    npages = -(-cap // 256)
    key = (K.device, npages)
    bt = _BT.get(key)
    if bt is None:
        bt = _BT[key] = torch.arange(npages, dtype=torch.int32, device=K.device)
    out = torch.empty((T, 24, 256), dtype=torch.float16, device=q16.device)
    launch(_lib().qsa_pf_launch, q16, K, V, bt, idx, out, q16.stride(0), out.stride(0),
           256, K.stride(0), cap, npages, T, float(scale))
    return out
