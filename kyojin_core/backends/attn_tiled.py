# SPDX-License-Identifier: MIT
"""Shape-stable, bounded GQA attention over a static fp16 KV for the eager prefill paths of `attn_kernels.attn_gqa`.

Why: on ROCm without a flash kernel for the shape (gfx1151 without AOTriton experimental), a masked `F.scaled_dot_product_attention` over
`K[:need]` falls to the MATH backend. It materialises fp32 scores `[n_head, T, need]`, its softmax, and (`enable_gqa`) K / V repeated per head.
All of these get a new, larger shape every prefill chunk, so the caching allocator cannot reuse its blocks. On qwen4_exp kv16 at 24K this gives
98.1 GB reserved for 66 GB allocated.

`gqa_attn_tiled` walks the keys in tiles of a fixed width (`tile_k()`, 2048) with an online softmax (fp32, like MATH):
- every tile has the same shape. The last one is a full-width window ending at `need`, and its columns already covered are masked;
- the transient per call is one score tile `[n_head, T, tile]` fp32, whatever `need` is;
- K / V are never repeated per head: the queries are grouped per kv head.
Rows with no visible key return 0 (MATH returns NaN there; the callers always keep the diagonal visible).

Enabled on ROCm / HIP builds only (caps.tiled_attn); CUDA keeps its SDPA kernels. On Strix, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True alone already removes the fragmentation; the tiled path is a speed /
bounded-transient option.
Strix gate 30/11 (qwen4_exp, ec881f9c, chunk 1024, expandable_segments on both arms, one process per arm): 32K prefill 190.8 tok/s vs 181.8 SDPA
(+4.9 %, tile 1024 +4.4 %, 4096 +3.4 %); peak 66.6 / 66.8 / 67.3 GB at 8K / 16K / 32K vs 68.3 / 70.8 / 75.7 (flat, -8.5 GB at 32K); last-position
KL vs SDPA <= 4.1e-3 with top-1 unchanged (SDPA vs itself in a new process: up to 1.4e-3); served passkey 32K OK."""
from __future__ import annotations


import torch

from kyojin_core.backends import caps

DEFAULT_TILE = 2048


from kyojin_core.backends.common import make_device_cap_flag
from kyojin_core.kv import dense_plan as DP

enabled = make_device_cap_flag(caps.of, "tiled_attn")


def tile_k() -> int:
    return DEFAULT_TILE


def _mask_view(mask, n_kv, g, T, need):
    """bool mask broadcastable to [n_head, T, need] (SDPA attn_mask contract) -> [n_kv | 1, g | 1, T | 1, need | 1]"""
    fit = DP.fit_mask(mask.shape, (1, n_kv * g, T, need))
    if fit is None:
        raise ValueError(f"attn mask {tuple(mask.shape)} is not broadcastable to [{n_kv * g}, {T}, {need}]")
    m = mask.to(torch.bool).reshape(fit)
    return m if fit[1] == 1 else m.reshape(n_kv, g, *fit[2:])


@torch.no_grad()
def gqa_attn_tiled(qh, K, V, need: int, *, mask=None, qpos=None, scale=None, tile: int | None = None):
    """qh [n_head, T, D]; K, V [n_kv, cap >= need, D] (head h reads kv h // (n_head // n_kv), as SDPA enable_gqa).
    Visible keys: `mask` (bool, broadcastable to [n_head, T, need], True = visible) and / or `qpos` [T] (causal: key j visible iff j <= qpos[t]).
    Returns [n_head, T, D] in qh.dtype."""
    H, T, D = qh.shape
    n_kv = K.shape[0]
    if H % n_kv:
        raise ValueError(f"n_head {H} not a multiple of n_kv {n_kv}")
    if not 0 < need <= K.shape[1]:
        raise ValueError(f"need {need} outside (0, {K.shape[1]}]")
    if mask is None and qpos is None:
        raise ValueError("gqa_attn_tiled needs a mask or qpos")
    g = H // n_kv
    tile = int(tile or tile_k())
    w = min(tile, need)
    dev = qh.device
    q = qh.reshape(n_kv, g * T, D).float() * (D ** -0.5 if scale is None else scale)   # out of place: an fp32 qh reshapes to a view of the caller's tensor
    m4 = _mask_view(mask, n_kv, g, T, need) if mask is not None else None
    qp = qpos.reshape(T, 1).to(device=dev, dtype=torch.long) if qpos is not None else None
    acc = torch.zeros(n_kv, g * T, D, dtype=torch.float32, device=dev)
    mx = torch.full((n_kv, g * T, 1), float("-inf"), dtype=torch.float32, device=dev)
    den = torch.zeros(n_kv, g * T, 1, dtype=torch.float32, device=dev)
    ar = torch.arange(w, device=dev)
    for j0 in range(0, need, tile):
        w0 = j0 if j0 + w <= need else need - w                 # the last tile: a full window ending at need (fixed shape)
        s = torch.bmm(q, K[:, w0:w0 + w].float().transpose(1, 2))   # [n_kv, g*T, w] fp32: the one tile-sized transient
        s4 = s.view(n_kv, g, T, w)
        cols = ar + w0
        vis = None
        if qp is not None:
            vis = cols[None, :] <= qp                             # [T, w]
        if w0 < j0:
            old = (cols >= j0)[None, :]
            vis = old if vis is None else vis & old
        if m4 is not None:
            mt = m4[..., w0:w0 + w] if m4.shape[-1] != 1 else m4
            vis = mt if vis is None else mt & vis
        s4.masked_fill_(~vis, float("-inf"))
        m_new = torch.maximum(mx, s.amax(-1, keepdim=True))
        m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        s.sub_(m_safe).exp_()                                     # p, in place
        alpha = (mx - m_safe).exp_()
        den.mul_(alpha).add_(s.sum(-1, keepdim=True))
        acc.mul_(alpha).add_(torch.bmm(s, V[:, w0:w0 + w].float()))
        mx = m_new
        del s, s4, vis
    out = acc.div_(den.clamp_min_(1e-30))                         # a row with no visible key: acc = 0 -> 0
    return out.reshape(n_kv, g, T, D).reshape(H, T, D).to(qh.dtype)
