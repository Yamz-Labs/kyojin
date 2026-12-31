# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li (flash-linear-attention, MIT: see LICENSE); exllamav3 changes
# Chunk-local scaled cumulative sum of the log-space gates along time (fp32 accumulate): [B, T, H] (GDN) or [B, T, H, S] (KDA).

import torch
import triton
import triton.language as tl
from .utils import autotune_cache_kwargs

BS = 32         # not autotuned: the tile width changes the scan's rounding (16 / 32 / 64 give other bits), a timing draw must not pick the output; as kda_gate


@triton.jit(do_not_specialize=['T'])
def _cumsum_kernel(
    s,
    o,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
):
    """one (channel tile of [B, T, H, S], 64-row chunk, sequence x head); S = BS = 1: the scalar (B, T, H) gates"""
    i_s, i_t, i_bh = tl.program_id(0), tl.program_id(1).to(tl.int64), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    bos = i_b * T

    o_t = i_t * BT + tl.arange(0, BT)
    o_s = i_s * BS + tl.arange(0, BS)
    m_s = (o_t[:, None] < T) & (o_s[None, :] < S)
    p_s = s + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
    p_o = o + (bos * H + i_h) * S + o_t[:, None] * (H*S) + o_s[None, :]
    # [BT, BS]
    b_s = tl.load(p_s, mask=m_s, other=0.0).to(tl.float32)
    b_o = tl.cumsum(b_s, axis=0)
    b_o *= scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_s)


def _tuned(bs_list, num_warps, key):
    return triton.autotune(configs=[triton.Config({'BS': BS}, num_warps=nw) for BS in bs_list for nw in num_warps], key=key,
                           **autotune_cache_kwargs)(_cumsum_kernel)


cumsum_scalar_kernel = _tuned([1], [1, 2, 4, 8], ['B', 'H', 'BT'])
cumsum_vector_kernel = _tuned([BS], [2, 4, 8], ['B', 'H', 'S', 'BT'])


def chunk_local_cumsum(g: torch.Tensor, chunk_size: int, scale: float) -> torch.Tensor:
    """g.view(B, NT, BT, H, -1).cumsum(2) * scale, as fp32"""
    if g.ndim not in (3, 4):
        raise ValueError(f"Unsupported input shape {g.shape}, which should be (B, T, H) or (B, T, H, S)")
    assert chunk_size & (chunk_size - 1) == 0, "chunk_size must be a power of 2"
    B, T, H, *S = g.shape
    BT = chunk_size
    NT = triton.cdiv(T, BT)
    g = g.contiguous()
    o = torch.empty_like(g, dtype=torch.float)
    kernel, width = (cumsum_vector_kernel, S[0]) if S else (cumsum_scalar_kernel, 1)
    with torch.cuda.device(g.device.index):
        kernel[lambda meta: (triton.cdiv(width, meta['BS']), NT, B * H)](s=g, o=o, scale=scale, T=T, B=B, H=H, S=width, BT=BT)
    return o
