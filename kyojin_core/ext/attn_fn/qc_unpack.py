# SPDX-License-Identifier: MIT
"""Row unpack of the packed KV cache, written once. A group of 32 values owns BITS words split into power-of-two bit planes
(8, 4, 2, 1 in that order), so every width expands with vectorized shifts. KT: (HD_PAD, rows) tiles, else (rows, HD_PAD)."""
import triton
import triton.language as tl


@triton.jit
def _qc_words(qh, row_words, mask_n, pbase, W: tl.constexpr, BITS: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr,
              KT: tl.constexpr):
    """One plane's raw word tile, (WPH_PAD, BLOCK_N) for K (KT), (BLOCK_N, WPH_PAD) for V: this plane's words sit at
    [pbase, pbase + W) within each group. HD_PAD >= head_dim (a power of two) pads a non-power-of-two head width with zero
    columns: words past the real width are masked, so tl.arange stays a power of two."""
    WPH: tl.constexpr = head_dim * W // 32   # words per head slice in this plane
    WPH_PAD: tl.constexpr = HD_PAD * W // 32
    garr = tl.arange(0, WPH_PAD)
    cols = (garr // W) * BITS + pbase + (garr % W)
    if KT:
        ptr = qh + row_words[None, :] + cols[:, None]
        mk = mask_n[None, :]
        gm = (garr < WPH)[:, None]
    else:
        ptr = qh + row_words[:, None] + cols[None, :]
        mk = mask_n[:, None]
        gm = (garr < WPH)[None, :]
    if WPH_PAD > WPH:
        return tl.load(ptr, mask = mk & gm, other = 0)
    return tl.load(ptr, mask = mk, other = 0)


@triton.jit
def _qc_expand(w, W: tl.constexpr, HD_PAD: tl.constexpr, KT: tl.constexpr):
    """the W-bit codes of a plane's words, HD_PAD along the head axis"""
    VPW: tl.constexpr = 32 // W              # values per word
    if KT:
        nib = (w[:, None, :] >> (tl.arange(0, VPW) * W)[None, :, None]) & ((1 << W) - 1)
        return tl.reshape(nib, (HD_PAD, w.shape[1]))
    else:
        nib = (w[:, :, None] >> (tl.arange(0, VPW) * W)[None, None, :]) & ((1 << W) - 1)
        return tl.reshape(nib, (w.shape[0], HD_PAD))


@triton.jit
def _qc_scales(scales, tok_rows, kv_head, mask_n, n_kv_heads: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr,
               KT: tl.constexpr):
    """the per-group fp16 scales of the tile's rows: (G_PAD, rows) (KT) or (rows, G_PAD)"""
    GPT: tl.constexpr = n_kv_heads * head_dim // 32
    G: tl.constexpr = head_dim // 32
    G_PAD: tl.constexpr = HD_PAD // 32
    garr = tl.arange(0, G_PAD)
    if KT:
        sptr = scales + tok_rows[None, :] * GPT + (kv_head * G + garr)[:, None]
        smk = mask_n[None, :]
        sgm = (garr < G)[:, None]
    else:
        sptr = scales + tok_rows[:, None] * GPT + (kv_head * G + garr)[None, :]
        smk = mask_n[:, None]
        sgm = (garr < G)[None, :]
    if G_PAD > G:
        return tl.load(sptr, mask = smk & sgm, other = 0.0)
    return tl.load(sptr, mask = smk, other = 0.0)


@triton.jit
def _qc_midpoint(raw, sc, BITS: tl.constexpr, HD_PAD: tl.constexpr, KT: tl.constexpr):
    """codes + group scales -> fp16 values on the linear midpoint grid (still in the rotated domain)"""
    G_PAD: tl.constexpr = HD_PAD // 32
    if KT:
        scx = tl.reshape(tl.broadcast_to(sc[:, None, :], (G_PAD, 32, sc.shape[1])), (HD_PAD, sc.shape[1]))
    else:
        scx = tl.reshape(tl.broadcast_to(sc[:, :, None], (sc.shape[0], G_PAD, 32)), (sc.shape[0], HD_PAD))
    mh = (1 << (BITS - 1)) - 0.5
    inv_m = 1.0 / (1 << (BITS - 1))
    return ((raw.to(tl.float32) - mh) * (scx.to(tl.float32) * inv_m)).to(tl.float16)
