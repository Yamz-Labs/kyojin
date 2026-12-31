# SPDX-License-Identifier: MIT
"""Neutral torch compositions shared by every backend: masked prefill SDPA (row-blocked, lower-right causal bias or bool mask)."""
from __future__ import annotations

import torch
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.kv.dense_plan import prompt_call_rows

try:                                                                  # with the module, never at the first call: it loads torch's compiler stack (0.7 s), inside a
    from torch.nn.attention.bias import causal_lower_right            # request that is every user of the server waiting
except ImportError:
    causal_lower_right = None


def pf_sdpa_lr() -> bool:
    """KYOJIN_PF_SDPA_LR (default 1; 0 = the bool mask): express the masked prefill as torch's causal_lower_right bias instead of a bool [rows, keys]
    mask. A bool mask with enable_gqa has no fused kernel (EFFICIENT raises "No available kernel"), so SDPA falls back to MATH and materialises
    [heads, rows, keys]; the lower-right causal bias takes flash / mem-efficient (RTX 3090, 16 q / 2 kv heads, hd 256: 2K rows x 8K keys 28.5 -> 2.8 ms).
    Same function (rows at n0 .. n0 + T - 1 see keys [0, n0 + T)), not bit-identical (maxabs ~1e-4 fp16)."""
    return _flags.value("pf_sdpa_lr") == "1"


def causal_bias(rows: int, keys: int):
    """torch's lower-right causal bias (the last `rows` rows over `keys` keys: flash / mem-efficient SDPA), None = a torch without it"""
    return None if causal_lower_right is None else causal_lower_right(rows, keys)


def gqa_sdpa(q, k, v, mask, scale=None):
    """SDPA of q [B, n_head, T, hd] over k / v [B | 1, n_kv, keys, hd] (head h reads kv h // groups) under a mask alike for every head. A bool mask with
    enable_gqa runs on MATH, which copies K and V to every query head in fp32: 2 x 292 MiB for a 5-row tail over 18.7K keys (16 heads of 256), for
    3 MiB of work. The heads of one kv head are rows of it instead: the same scores, no copy, the memory-efficient kernel (RTX 3090: 955 -> 3 MiB,
    3.2 -> 1.3 ms, error against fp64 unchanged). A causal bias object and an unmasked call take flash with enable_gqa as they are."""
    F = torch.nn.functional
    B, H, T, hd = q.shape
    n_kv = k.shape[1]
    g = H // n_kv
    bool_mask = isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and (mask.dim() == 2 or mask.shape[-3] == 1)
    if g == 1:                                                       # (a torch without enable_gqa takes this call too)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    if not bool_mask:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=True)
    m = mask[None, None] if mask.dim() == 2 else mask
    if m.shape[-2] != 1:                                             # one mask row per query row: again for each head of the group
        m = m.repeat(1, 1, g, 1)
    return F.scaled_dot_product_attention(q.reshape(B, n_kv, g * T, hd), k, v, attn_mask=m, scale=scale).reshape(B, H, T, hd)


def masked_prefill_sdpa(qh, K, V, n0: int, rows: int | None = None, lr: bool | None = None, window: int = 0):
    """causal attention of T query rows at positions n0 .. n0 + T - 1 over keys [0, n0 + T): qh [H, T, hd], K / V [n_kv, >= n0 + T, hd] -> [H, T, hd].
    One call = one session, contiguous positions, keys = the rows [0, n0 + T) of its own KV (no padding, no packed segments): the mask is exactly
    lower-right causal. With `rows` (default: kv/dense_plan.prompt_call_rows; 0 = one call) below T, the rows go in blocks and each block attends only up to its own last row (the bool mask makes SDPA
    materialise [heads, rows, keys] scores: in blocks they stay block x ctx).
    With `lr` (default pf_sdpa_lr()) the mask is the lower-right causal bias (fused kernel, no score matrix); bool mask otherwise.
    `window` > 0 (a sliding window: key j visible to row i iff i - window < j <= i) is not lower-right causal: always the bool mask, never LR."""
    F = torch.nn.functional
    T, dev = qh.shape[1], qh.device
    if K.shape[1] < n0 + T or V.shape[1] < n0 + T:
        raise ValueError(f"masked_prefill_sdpa: KV has {K.shape[1]} rows < n0 + T = {n0 + T}")
    use_lr = (pf_sdpa_lr() if lr is None else bool(lr)) and not window
    R = int(rows) if rows is not None else prompt_call_rows(T, n0, qh.shape[2]) if use_lr and qh.is_cuda else 0
    spans = [(0, T)] if R <= 0 or T <= R else [(r0, min(T, r0 + R)) for r0 in range(0, T, R)]
    outs = []
    for r0, r1 in spans:
        kn = n0 + r1
        m = causal_bias(r1 - r0, kn) if use_lr else None
        if m is None:
            qpos = (n0 + torch.arange(r0, r1, device=dev))[:, None]
            kpos = torch.arange(kn, device=dev)[None, :]
            m = kpos <= qpos
            if window:
                m = m & (kpos > qpos - int(window))
        outs.append(gqa_sdpa(qh[None, :, r0:r1], K[None, :, :kn], V[None, :, :kn], m)[0])
    return outs[0] if len(outs) == 1 else torch.cat(outs, 1)
