# SPDX-License-Identifier: MIT
"""Unified Triton paged quantized KV cache writer and dequantizer (CUDA and ROCm).

Replaces C++ `cache/q_cache.cu` on CUDA and PyTorch fallbacks on ROCm with one source:
same power-of-two bit-plane format and bitwise-identical float32 operation order
(unnormalised H32 butterfly W=1,2,4,8,16, * 1/sqrt(32), scale = absmax + 1e-10,
codes = floor(v / scale * 2^(B-1) + 2^(B-1)), inverse = (q - (2^(B-1) - 0.5)) * (s * r32 / 2^(B-1))).
Both launches pass enable_fp_fusion=False: Triton otherwise fuses that product into the butterfly's first add (FMA), which changes the last bit."""
import triton
import triton.language as tl

from kyojin_core.ext.attn_fn.qc_unpack import _qc_expand


@triton.jit
def _h32_stage(x, G: tl.constexpr, W: tl.constexpr):
    N: tl.constexpr = 16 // W
    y = tl.reshape(x, (G, N, 2, W))
    y = tl.permute(y, (0, 1, 3, 2))
    lo, hi = tl.split(y)
    y = tl.join(lo + hi, lo - hi)
    y = tl.permute(y, (0, 1, 3, 2))
    return tl.reshape(y, (G, 32))


@triton.jit
def _h32(x, G: tl.constexpr):
    """unnormalised H32 butterfly over the rows of x [G, 32]"""
    x = _h32_stage(x, G, 1)
    x = _h32_stage(x, G, 2)
    x = _h32_stage(x, G, 4)
    x = _h32_stage(x, G, 8)
    return _h32_stage(x, G, 16)


@triton.jit
def _pack_plane(rows, c, m2, BG: tl.constexpr, BITS: tl.constexpr, W: tl.constexpr):
    """the W-bit plane of the codes c [BG, 32] (0 < W & BITS), after the wider planes of the row"""
    N: tl.constexpr = 32 // W
    f = tl.reshape((c >> (BITS & (W - 1))) & ((1 << W) - 1), (BG, W, N))
    words = tl.sum(f << ((tl.arange(0, N) * W)[None, None, :]), axis=2)
    tl.store(rows + (BITS & (16 - 2 * W)) + tl.arange(0, W)[None, :], words, mask=m2)


@triton.jit
def _unpack_plane(q, rows, m2, BITS: tl.constexpr, W: tl.constexpr):
    """q with the W-bit plane (0 < W & BITS) shifted in"""
    w = tl.load(rows + (BITS & (16 - 2 * W)) + tl.arange(0, W)[None, :], mask=m2, other=0)
    return (q << W) | _qc_expand(w, W, 32, False)


@triton.jit
def _quant_row_bits(inp, out, sc, src, dst, g_tile, G, BG: tl.constexpr, BITS: tl.constexpr):
    """One KV row quantised for any width 2..8 (8 = the single-plane case): codes = floor(v/scale * 2^(B-1) + 2^(B-1)) clamped to [0, 2^B), packed as the cache's
    power-of-two bit planes, highest plane first (8, 4, 2, 1 bits per value, the planes B contains); plane of width W is W words,
    value i of the group in word i // (32 / W) at bit (i % (32 / W)) * W."""
    og_1d = g_tile * BG + tl.arange(0, BG)
    gm = og_1d < G
    og = og_1d[:, None]
    m2 = gm[:, None]
    oi = tl.arange(0, 32)[None, :]
    x = tl.load(inp + src * (G * 32) + og * 32 + oi, mask=m2, other=0.0).to(tl.float32)
    x = _h32(x, BG) * 0.17677669529663688
    s = tl.max(tl.abs(x), axis=1) + 1.0e-10
    inv = tl.math.div_rn(tl.full((BG,), 1.0, tl.float32), s)
    v = x * inv[:, None]
    M: tl.constexpr = float(1 << (BITS - 1))
    c = tl.floor(v * M + M)
    c = tl.minimum(tl.maximum(c, 0.0), float((1 << BITS) - 1)).to(tl.int32)
    rows = out + dst * (G * BITS) + og * BITS
    if BITS & 8:
        _pack_plane(rows, c, m2, BG, BITS, 8)
    if BITS & 4:
        _pack_plane(rows, c, m2, BG, BITS, 4)
    if BITS & 2:
        _pack_plane(rows, c, m2, BG, BITS, 2)
    if BITS & 1:
        _pack_plane(rows, c, m2, BG, BITS, 1)
    tl.store(sc + dst * G + og_1d, s.to(tl.float16), mask=gm)


@triton.jit
def _quant_cache_paged_bits_kernel(
    k_in, v_in, k_out, v_out, k_sc, v_sc, seqlens, btable,
    seq_len, pages_per_seq, G, sess, SESS: tl.constexpr, PAGE_SIZE: tl.constexpr, BG: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr,
):
    row = tl.program_id(0)
    g_tile = tl.program_id(1)
    b = row // seq_len
    t = row % seq_len
    if SESS:                                   # triton_paged._paged_attn_decode_split_kernel's table
        k_out = k_out + tl.multiple_of(tl.load(sess + b * 4), 4)
        k_sc = k_sc + tl.multiple_of(tl.load(sess + b * 4 + 1), 8)
        v_out = v_out + tl.multiple_of(tl.load(sess + b * 4 + 2), 4)
        v_sc = v_sc + tl.multiple_of(tl.load(sess + b * 4 + 3), 8)
    tok = tl.load(seqlens + b) + t
    page = tl.load(btable + b * pages_per_seq + tok // PAGE_SIZE)
    dst = page.to(tl.int64) * PAGE_SIZE + tok % PAGE_SIZE
    src = row.to(tl.int64)
    _quant_row_bits(k_in, k_out, k_sc, src, dst, g_tile, G, BG, KB)
    _quant_row_bits(v_in, v_out, v_sc, src, dst, g_tile, G, BG, VB)


def _layout(k_packed, k_scales, v_packed):
    """(groups, K bits, V bits) of a packed cache, or ValueError for what these kernels do not take"""
    G = k_scales.shape[-1]
    kb, vb = k_packed.shape[-1] // G, v_packed.shape[-1] // G
    if not (2 <= kb <= 8 and 2 <= vb <= 8):
        raise ValueError(f"unsupported K/V bitrates ({kb}, {vb}); expected 2..8")
    return G, kb, vb


def quant_cache_paged(
    k_in, k_out, k_out_scales, v_in, v_out, v_out_scales,
    cache_seqlens, block_table, page_size: int, seq_len: int, sess=None,
):
    """Pack the contiguous fp16 rows k_in / v_in [bsz * seq_len, .] at positions cache_seqlens[b] .. of the block table (sess: of each session's own store)."""
    G, kb, vb = _layout(k_out, k_out_scales, v_out)
    bsz = block_table.shape[0]
    if bsz <= 0 or seq_len <= 0 or G <= 0:
        return
    BG = 16
    _quant_cache_paged_bits_kernel[(bsz * seq_len, triton.cdiv(G, BG))](
        k_in, v_in, k_out, v_out, k_out_scales, v_out_scales, cache_seqlens, block_table,
        seq_len, block_table.shape[1], G, sess, sess is not None, PAGE_SIZE=int(page_size), BG=BG, KB=kb, VB=vb, num_warps=2, enable_fp_fusion=False)


@triton.jit
def _dequant_row_bits(inp, sc, out, src, dst, g_tile, G, BG: tl.constexpr, BITS: tl.constexpr):
    """Inverse of _quant_row_bits for any width 2..8: exact fp32 op order matching
    q_cache_kernels.cuh::dequant_block_x4 (bit-plane unpack -> (q - (2^(B-1) - 0.5)) * (s * r32 / 2^(B-1))
    -> H32 butterfly W=1,2,4,8,16 -> fp16 store)."""
    og_1d = g_tile * BG + tl.arange(0, BG)
    gm = og_1d < G
    og = og_1d[:, None]
    m2 = gm[:, None]
    rows = inp + src * (G * BITS) + og * BITS
    q = tl.zeros((BG, 32), dtype=tl.int32)
    if BITS & 8:
        q = _unpack_plane(q, rows, m2, BITS, 8)
    if BITS & 4:
        q = _unpack_plane(q, rows, m2, BITS, 4)
    if BITS & 2:
        q = _unpack_plane(q, rows, m2, BITS, 2)
    if BITS & 1:
        q = _unpack_plane(q, rows, m2, BITS, 1)
    s = tl.load(sc + src * G + og_1d, mask=gm, other=0.0).to(tl.float32)
    s = s * 0.17677669529663688
    MH: tl.constexpr = float(1 << (BITS - 1)) - 0.5
    INV_MF: tl.constexpr = 1.0 / float(1 << (BITS - 1))
    sm = s * INV_MF
    x = (q.to(tl.float32) - MH) * sm[:, None]
    x = _h32(x, BG)
    oi = tl.arange(0, 32)[None, :]
    tl.store(out + dst * (G * 32) + og * 32 + oi, x.to(tl.float16), mask=m2)


@triton.jit
def _dequant_cache_paged_kernel(
    k_in, k_sc, k_out, v_in, v_sc, v_out, seqlens, btable,
    pages_per_seq, G, bonus_len,
    PAGE_SIZE: tl.constexpr, BG: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr,
):
    row = tl.program_id(0)
    g_tile = tl.program_id(1)
    tot_per_seq = pages_per_seq * PAGE_SIZE
    b = row // tot_per_seq
    token_idx = row % tot_per_seq
    max_token_idx = tl.load(seqlens + b) + bonus_len
    if token_idx >= max_token_idx:
        return
    page_idx = token_idx // PAGE_SIZE
    tok_in_page = token_idx % PAGE_SIZE
    mapped_page = tl.load(btable + b * pages_per_seq + page_idx)
    src = mapped_page.to(tl.int64) * PAGE_SIZE + tok_in_page
    dst = (b.to(tl.int64) * pages_per_seq + page_idx) * PAGE_SIZE + tok_in_page
    _dequant_row_bits(k_in, k_sc, k_out, src, dst, g_tile, G, BG, KB)
    _dequant_row_bits(v_in, v_sc, v_out, src, dst, g_tile, G, BG, VB)


def dequant_cache_paged_window(
    k_in, k_in_scales, k_out, v_in, v_in_scales, v_out,
    cache_seqlens, block_table, page_size: int, bonus_len: int,
):
    """Dequantize the referenced window into compact fp16 scratch at page (b * pages_per_seq + p)."""
    G, kb, vb = _layout(k_in, k_in_scales, v_in)
    bsz, pages_per_seq = block_table.shape[0], block_table.shape[1]
    if k_out.shape[0] < bsz * pages_per_seq:
        raise ValueError(f"scratch too small for block table span: {k_out.shape[0]} < {bsz * pages_per_seq}")
    if bsz <= 0 or pages_per_seq <= 0 or G <= 0:
        return
    BG = 16
    _dequant_cache_paged_kernel[(bsz * pages_per_seq * int(page_size), triton.cdiv(G, BG))](
        k_in, k_in_scales, k_out, v_in, v_in_scales, v_out, cache_seqlens, block_table,
        pages_per_seq, G, int(bonus_len), PAGE_SIZE=int(page_size), BG=BG, KB=kb, VB=vb, num_warps=2, enable_fp_fusion=False,
    )
