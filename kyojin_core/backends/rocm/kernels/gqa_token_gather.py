# SPDX-License-Identifier: MIT
"""Token-level sparse GQA prefill (DSA top-K rows) on the gfx11 WMMA gather kernel of the MLA path (dsa_lat_gather_pf), keys and values read where the
store has them. Each row reads only its selected keys (O(T * K), not O(T * context) like the dense-mask CK fmha); fp32 scores / fp16 P like the dense
kernels, the maths is the same softmax over the same key set (not bit-identical: accumulation order)."""
from __future__ import annotations

import torch

DENSE_KEYS = 3          # below this many keys per selected one the dense masked kernel is the faster (gfx1151, 16 heads x 256: 0.8 ns a key of the store, 2.1 ns a selected one)


def covers(n_head: int, n_kv: int, head_dim: int, K, device) -> bool:
    from . import dsa_lat_gather_pf as G
    return (n_head % (16 * n_kv) == 0 and K.dtype == torch.float16 and K.stride(-1) == 1 and K.stride(0) % 8 == 0 and K.stride(1) % 8 == 0
            and K.data_ptr() % 16 == 0 and G.covers_shape(n_head, 2 * head_dim, head_dim, device))


def sorted_rows(idx, valid, need: int):
    """selected key ids ascending per row with the padding last -> (idx int32 [T, K], cnt int32 [T])"""
    from kyojin_core.backends import torch_key_attn_rows as KR
    if KR.sorts(idx, need):
        return KR.sorted_ids(idx, valid, need)
    big = torch.iinfo(torch.int32).max
    ki = torch.where(valid, idx.to(torch.int32), torch.full((), big, dtype=torch.int32, device=idx.device))
    ki, _ = torch.sort(ki, dim=1)
    cnt = valid.sum(1, dtype=torch.int32)
    return torch.where(ki < need, ki, torch.zeros_like(ki)).contiguous(), cnt


def prefill(q, K, V, allow, need: int, scale: float):
    """q [T, H, hd] fp16, K / V [n_kv, cap, hd] fp16 (rows < need written), allow: the KeyAllow of T rows, ids < need -> [T, H, hd] fp16 (None: not covered)"""
    from . import dsa_lat_gather_pf as G
    if not covers(q.shape[1], K.shape[0], q.shape[2], K, q.device) or K.stride() != V.stride() or V.data_ptr() % 16:
        return None
    from kyojin_core.backends.torch_key_attn_rows import listed
    rows = listed(allow.ids.to(q.device)) if allow.ids is not None else sorted_rows(allow.idx.to(q.device), allow.valid.to(q.device), need)
    return G.kv_attn(q, K, V, *rows, scale)
