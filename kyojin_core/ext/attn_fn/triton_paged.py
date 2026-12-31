"""Paged attention over the packed (2..8 bit) KV cache, CUDA + ROCm: a split-K decode kernel and a prefill kernel (also over the fp16
window staged from that cache) with one combine for both. Causal, no window, no sinks: the packed store refuses such layers
(kv/qc_static.py). CUDA decode tries the tensor-core qdec kernels first (qdec.py), gfx11.5 the qdec.hip ones.

The decode split / combine pair and the row layout come from upstream exllamav3 1.6.0 (MIT licence, Turboderp)."""
import ctypes
import functools
import os
from types import SimpleNamespace

import torch

import triton
import triton.language as tl

from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import packed_plan as PP
from kyojin_core.kv import paged as PG
from kyojin_core.backends.ck_mla import ck_symbol
from kyojin_core.backends.triton_row_ops import softmax_step

from . import qdec
from .kvwin_triton import ring_split, stage_patch
from .qc_unpack import _qc_expand, _qc_midpoint, _qc_scales, _qc_words
from .qwrite_triton import dequant_cache_paged_window


# Quantized-cache support: the cache stores t = quant(H32 x / sqrt(32) / s) per 32-value group
# (see exllamav3_ext/cache/q_cache_kernels.cuh). Because the rotation is orthonormal and block-
# diagonal (never crossing heads), it folds out of the attention inner loop entirely:
# q . k_hat = (H q / sqrt(32)) . (t s), and the output only needs one inverse rotation at the
# end: o = H o_lin / sqrt(32). So the in-loop dequant is a plain unpack-and-scale, and q/output
# are rotated once per program with a 32x32 tl.dot against Hs = H32 / sqrt(32) (involutory).

# the device table of the paged kernels (kv/packed_plan)
_ROCM = bool(torch.version.hip)
# prefill tiles (block_m, block_n, warps, stages) for head_dim <= 128 / <= 256 / wider
_PF_TILES = (
    # CUDA: four warps over the tile like upstream exllamav3 1.6.0 (MIT; "eight warps split the rows below the 16-row MMA granularity and
    # stall the dots", issue #384); ROCm keeps its eight
    ((128, 64, 8, 2) if _ROCM else (128, 32, 4, 2)),
    # gfx1151, MiMo geometry (qk 192 -> 256 tile, 16 q heads per kv head), 2048-row chunk: (128, 32, 8, 2) runs 3-4x faster than (64, 32, 8, 2)
    ((128, 32, 8, 2) if _ROCM else (64, 32, 4, 2)),
    # CUDA, head_dim 512 (Gemma-4 global layers): 32-key tiles run x1.25-1.35 over 16 keys at 512-4096-row chunks on an RTX 3090; ROCm keeps its tile
    ((32, 16, 4, 2) if _ROCM else (32, 32, 4, 2)),
)

# CUDA, 128 < head_dim <= 256, one sequence: after the staging pass the window is contiguous fp16, so the chunk runs as one
# FlashAttention-2 call (torch SDPA flash backend) over past + chunk keys with a bottom-right aligned causal mask. RTX 3090,
# Qwen3.8 geometry (hd 256), whole 64K prompt in 2048-row chunks: x0.80 of the Triton kernel per layer, error vs an fp32
# reference within x1.06 of the Triton kernel's; at hd 128 the Triton kernel is faster (x1.15-1.27), so it keeps those.
# EXL3_PF_FA2=0 restores the Triton kernel
_pf_fa2 = os.environ.get("EXL3_PF_FA2", "1") == "1" and torch.version.hip is None

# The chunk runs as sub-calls of this many query rows (each over the keys up to its own last row, same bottom-right causal
# mask, so every row sees the same keys in the same order; whole 1024-row sub-calls match one call bit for bit, a short
# remainder may take FA2's split-kv schedule and differ in the last bits). One FA2 call over a
# 4096-row chunk with a long past reaches 73-78 TFLOPS on an RTX 3090, 1024-row sub-calls 92 (2048: 87, 512: 81, 256: 84).
# 0 = one call
_pf_fa2_rows = int(os.environ.get("EXL3_PF_FA2_ROWS", "1024"))

# Query rows per slice of the prefill grid (single-split launches): the programs run slice by slice, each slice's rows over all heads
# before the next slice's. 0 = one wide q-block axis (the order before this knob). Same math per program, so bit-identical output.
# gfx1151, Qwen3.8-27B geometry (24 q / 4 kv heads, hd 256, 4096-row chunk): 1.26x at 4K past, 1.8x at 32K, 2.2x at 120K (the wide axis
# runs 10 TFLOPS at 120K, 256-row slices 21). Default on for ROCm only (CUDA not measured)
_pf_row_slice = int(os.environ.get("EXL3_PF_ROW_SLICE", "256" if torch.version.hip else "0"))

# ROCm waves_per_eu launch hint of the fp16 prefill kernel (hd <= 256); 0 = compiler default
_pf_waves_per_eu = int(os.environ.get("EXL3_PF_WAVES_PER_EU") or 2)

def _fa2_attend(q, k, v, scale, out):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.nn.attention.bias import causal_lower_right
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        o = torch.nn.functional.scaled_dot_product_attention(*(x.transpose(1, 2) for x in (q, k, v)), attn_mask=causal_lower_right(q.shape[1], k.shape[1]),
                                                             scale=scale, enable_gqa=True)
    out.copy_(o.transpose(1, 2))
    return True


# ROCm gfx1151, staged quantized-cache prefill, head_dim 128 / 256, one sequence: after the staging pass the window is contiguous fp16,
# so the chunk runs as one Composable Kernel fmha_fwd call (stock gfx115 128x64 tiles, causal bottom-right, GQA) over past + chunk keys.
# Qwen3.8 geometry (hd 256, 24q/4kv), 4096-row chunk at 4K/32K/120K past: 27.3/158.9/571.7 -> 21.6/122.8/461.7 ms (x1.26/1.29/1.24, 22 ->
# 28 TFLOPS); hd 128 32q/4kv x1.4-1.6; error vs an fp32 reference equal to the Triton kernel's. Served Qwen27 k4v4, 108K-token prompt (74K new):
# TTFT 270.6/271.4 -> 252.2/251.7 s (-7 %), 35K prompt -1.4 %. Needs libckpf.so, which no script of this tree builds (EXL3_PF_CK_SO
# gives its path). EXL3_PF_CK=auto (default): used when the library exists, silently Triton otherwise; 1 = required (warns if missing); 0 = off.
# Any miss falls back to the Triton kernel
_pf_ck_mode = os.environ.get("EXL3_PF_CK", "auto")


@functools.lru_cache(maxsize=None)
def _ckpf():
    """the CK entry point, None when off or missing"""
    if _pf_ck_mode == "0" or not _ROCM:
        return None
    fn, why = ck_symbol("EXL3_PF_CK_SO", "libckpf.so", "ckpf_fwd",
                        [ctypes.c_void_p] * 4 + [ctypes.c_int] * 7 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p, ctypes.c_int])
    if fn is not None:
        print(" -- EXL3_PF_CK: CK fmha_fwd prefill attention active")
    elif _pf_ck_mode == "1":
        print(f" !! EXL3_PF_CK=1 but {why}; using the Triton prefill kernel")
    return fn


def _ck_attend(q, k, v, scale, out):
    """one fmha_fwd call; it reads row-contiguous operands, so a slice of the heads is copied in and out. False: CK declines the shape"""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = out if out.is_contiguous() else torch.empty_like(q)
    _, q_len, n_qh, head_dim = q.shape
    r = _ckpf()(q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(), 1, q_len, k.shape[1], n_qh, k.shape[2], head_dim, head_dim, float(scale), 1,
                torch.cuda.current_stream(q.device).cuda_stream, 0)
    if r >= 0 and o is not out:
        out.copy_(o)
    return r >= 0


# EXL3_PF_CK_GQA=1: one call per kv head group (hq/n_kvh q heads, hk=1) instead of one call over every q head.
# Same per-head math, but the K/V window in flight is one group's instead of all groups': the group's q heads then
# hit each other's key tiles in L2 instead of re-reading them from DRAM. hd256 24q/4kv, 4096-row chunk, 114K past:
# one 24-head call 405 ms (29.0 TF, 231 GB/s = the stream roof) -> 4 calls of 6 heads 4x86 = 343 ms (34.2 TF),
# i.e. the op is DRAM-bound on the q-tile re-reads, not ALU-bound. Costs one contiguous copy of the group's q/k/v
# (a per-group head slice is not row-contiguous): 194 ms of the 114K chunk, paid against 1000 ms of attention.
# Default -1 = AUTO: on from EXL3_PF_CK_GQA_MINPAST cached tokens, off below it (the copies are a fixed cost that
# short chunks cannot pay for). Measured in ONE load, arms ABABAB x3, 4096-row chunk, whole chunk / CK kernel:
# past 32K -1.9 % / -7.0 %, 114K -5.6 % / -13.4 %, 262K -10.6 % / -17.5 % (the saving grows with depth because the
# group's window stops fitting in L2); 0 forces the single call everywhere, 1 forces the split everywhere.
# head_dim >= 256 only: at hd128 32q/4kv the same split is +14 % (one call 185.8 ms = 42.2 TF, 335 GB/s of K/V,
# i.e. that shape still rides in L2), so the narrow-head class keeps the single call.
def _ck_per_group(*shape):
    return PP.ck_per_group(*shape, int(os.environ.get("EXL3_PF_CK_GQA") or -1), int(os.environ.get("EXL3_PF_CK_GQA_MINPAST") or 65536))


def _window_kernel(head_dim: int):
    """the vendor attention over the staged window (kv/paged.window_prefill): FlashAttention-2 on CUDA, CK fmha on ROCm"""
    if _pf_fa2 and 128 < head_dim <= 256 and head_dim % 8 == 0:
        return SimpleNamespace(attend=_fa2_attend, rows=max(0, _pf_fa2_rows), per_group=lambda *shape: False, reads_past=False)
    if head_dim in (128, 256) and _ckpf() is not None:           # ROCm callers leave max_kv_len unset for some heads: one tiny sync per call; size-ok: the built instances of the vendor library
        return SimpleNamespace(attend=_ck_attend, rows=0, per_group=_ck_per_group, reads_past=True)
    return None


_get_h32 = PG.h32_unit          # the rotation of the packed kernels, also read by the other packed-store kernels


@triton.jit
def _rot_h32(x, h32, ROWS: tl.constexpr, head_dim: tl.constexpr):
    h = tl.load(h32 + tl.arange(0, 32)[:, None] * 32 + tl.arange(0, 32)[None, :])
    x2 = tl.reshape(x.to(tl.float16), (ROWS * head_dim // 32, 32))
    y = tl.dot(x2, h)
    return tl.reshape(y.to(tl.float16), (ROWS, head_dim))


# ---- packed K / V tiles --------------------------------------------------------------------------------------
# The cache packs each 32-value group into power-of-two bit planes (BITS = sum of its set bits), so every width expands with vectorized
# shifts; head_dim is a multiple of 32 and HD_PAD (a power of two >= head_dim) zero-pads the rest. Values stay in the rotated domain.
# _qp_planes loads and _qe expands, apart so that the decode loop can issue the next tile's loads before it expands the current one.

@triton.jit
def _qp_planes(qwords, scales, tok_rows, kv_head, mask_n,
               BITS: tl.constexpr, n_kv_heads: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr, KT: tl.constexpr):
    """Raw plane word tiles of one K (KT) or V tile + its scales; absent planes are (1, 1) zeros."""
    GPT: tl.constexpr = n_kv_heads * head_dim // 32
    G: tl.constexpr = head_dim // 32
    qh = qwords + kv_head * (G * BITS)
    row_words = tok_rows * (GPT * BITS)
    z = tl.zeros((1, 1), tl.int32)
    w8 = z
    w4 = z
    w2 = z
    w1 = z
    pbase = 0
    if BITS & 8:
        w8 = _qc_words(qh, row_words, mask_n, pbase, 8, BITS, head_dim, HD_PAD, KT)
        pbase += 8
    if BITS & 4:
        w4 = _qc_words(qh, row_words, mask_n, pbase, 4, BITS, head_dim, HD_PAD, KT)
        pbase += 4
    if BITS & 2:
        w2 = _qc_words(qh, row_words, mask_n, pbase, 2, BITS, head_dim, HD_PAD, KT)
        pbase += 2
    if BITS & 1:
        w1 = _qc_words(qh, row_words, mask_n, pbase, 1, BITS, head_dim, HD_PAD, KT)
    sc = _qc_scales(scales, tok_rows, kv_head, mask_n, n_kv_heads, head_dim, HD_PAD, KT)
    return w8, w4, w2, w1, sc


@triton.jit
def _qe(w8, w4, w2, w1, sc, BITS: tl.constexpr, HD_PAD: tl.constexpr, KT: tl.constexpr):
    """(HD_PAD, BLOCK_N) (KT) or (BLOCK_N, HD_PAD) fp16 tile from _qp_planes output, linear midpoint grid."""
    raw = tl.zeros((1, 1), tl.int32)  # replaced by first plane
    first = True
    if BITS & 8:
        raw = _qc_expand(w8, 8, HD_PAD, KT)
        first = False
    if BITS & 4:
        p = _qc_expand(w4, 4, HD_PAD, KT)
        raw = p if first else (raw << 4) | p
        first = False
    if BITS & 2:
        p = _qc_expand(w2, 2, HD_PAD, KT)
        raw = p if first else (raw << 2) | p
        first = False
    if BITS & 1:
        p = _qc_expand(w1, 1, HD_PAD, KT)
        raw = p if first else (raw << 1) | p
    return _qc_midpoint(raw, sc, BITS, HD_PAD, KT)


@triton.jit
def _qc_load(qwords, scales, tok_rows, kv_head, mask_n,
             BITS: tl.constexpr, n_kv_heads: tl.constexpr, head_dim: tl.constexpr, HD_PAD: tl.constexpr, KT: tl.constexpr):
    """fp16 K tile (HD_PAD, BLOCK_N) (KT) or V tile (BLOCK_N, HD_PAD)."""
    w8, w4, w2, w1, sc = _qp_planes(qwords, scales, tok_rows, kv_head, mask_n, BITS, n_kv_heads, head_dim, HD_PAD, KT)
    return _qe(w8, w4, w2, w1, sc, BITS, HD_PAD, KT)


@triton.jit
def _tok_rows(block_table_b, offs_n, n_end, page_size: tl.constexpr):
    """physical cache rows of the positions offs_n (positions >= n_end read page 0)"""
    page = offs_n // page_size
    phys = tl.load(block_table_b + page, mask=offs_n < n_end, other=0)
    return phys * page_size + (offs_n - page * page_size)


# ---- decode: split-K over the keys, one combine -------------------------------------------------------------

@triton.jit
def _paged_attn_decode_split_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,       # rows before this call's q_len new ones
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    split_len,           # runtime: derived from the block-table bound, changes as it grows
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    num_splits,          # runtime
    sess,                # SESS: int64 [batch, 4], the elements from k_cache / k_scales / v_cache / v_scales to that session's own store, whole 16 bytes
    SESS: tl.constexpr,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,      # power of two >= head_dim: tile width, zero-padded columns
    scale: tl.constexpr,
    FINAL: tl.constexpr,       # num_splits == 1: skip the combine pass, store directly to out
    STRIDE: tl.constexpr,      # rows of one sibling q head: q_len (rows packed densely) or q_len padded to a power of two
    BLOCK_ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KEY_LO: tl.constexpr,      # KVWIN: skip the sink positions < KEY_LO (the ring serves them)
    PIPE: tl.constexpr,        # load the next tile's words before expanding the current one
):
    """One program per (batch, kv_head, row block, kv split). The rows of a kv head are its (query position, sibling q head) pairs, so a
    program reads and dequantizes each K/V tile once for up to BLOCK_ROWS of them."""
    pid = tl.program_id(0)
    split = tl.program_id(1)

    group_size = n_q_heads // n_kv_heads
    h_blocks = tl.cdiv(STRIDE * group_size, BLOCK_ROWS)
    h_block = pid % h_blocks
    bh = pid // h_blocks
    batch = bh // n_kv_heads
    kv_head = bh - batch * n_kv_heads
    if SESS:
        k_cache = k_cache + tl.multiple_of(tl.load(sess + batch * 4), 4)
        k_scales = k_scales + tl.multiple_of(tl.load(sess + batch * 4 + 1), 8)
        v_cache = v_cache + tl.multiple_of(tl.load(sess + batch * 4 + 2), 4)
        v_scales = v_scales + tl.multiple_of(tl.load(sess + batch * 4 + 3), 8)

    rows = tl.arange(0, BLOCK_ROWS)
    row_idx = h_block * BLOCK_ROWS + rows
    row_q = row_idx % STRIDE
    row_h_local = row_idx // STRIDE
    q_head = kv_head * group_size + row_h_local
    valid_row = (row_q < q_len) & (row_h_local < group_size)

    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    q_base = ((batch * q_len + row_q) * n_q_heads + q_head) * head_dim
    q_tile = tl.load(q + q_base[:, None] + offs_d[None, :], mask=valid_row[:, None] & d_mask[None, :], other=0.0)
    q_tile = _rot_h32(q_tile, h32, BLOCK_ROWS, HD_PAD)

    total_k_len = tl.load(cache_seqlens + batch) + q_len
    q_abs = total_k_len - q_len + row_q

    n_start = split * split_len
    n_end = tl.minimum(n_start + split_len, total_k_len)

    m = tl.full((BLOCK_ROWS,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_ROWS,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_ROWS, HD_PAD), tl.float32)

    # the dummies keep the loop-carried names defined without PIPE
    z0 = tl.zeros((1, 1), tl.int32)
    zs = tl.zeros((1, 1), tl.float16)
    kw8 = z0
    kw4 = z0
    kw2 = z0
    kw1 = z0
    vw8 = z0
    vw4 = z0
    vw2 = z0
    vw1 = z0
    ksc = zs
    vsc = zs
    if PIPE:
        offs_p = n_start + tl.arange(0, BLOCK_N)
        rows_p = _tok_rows(block_table + batch * num_pages_per_seq, offs_p, n_end, page_size)
        kw8, kw4, kw2, kw1, ksc = _qp_planes(k_cache, k_scales, rows_p, kv_head, offs_p < n_end, QCK, n_kv_heads, head_dim, HD_PAD, True)
        vw8, vw4, vw2, vw1, vsc = _qp_planes(v_cache, v_scales, rows_p, kv_head, offs_p < n_end, QCV, n_kv_heads, head_dim, HD_PAD, False)

    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        tok_rows = _tok_rows(block_table + batch * num_pages_per_seq, offs_n, n_end, page_size)

        if PIPE:
            offs_x = offs_n + BLOCK_N
            rows_x = _tok_rows(block_table + batch * num_pages_per_seq, offs_x, n_end, page_size)
            nk8, nk4, nk2, nk1, nksc = _qp_planes(k_cache, k_scales, rows_x, kv_head, offs_x < n_end, QCK, n_kv_heads, head_dim, HD_PAD, True)
            nv8, nv4, nv2, nv1, nvsc = _qp_planes(v_cache, v_scales, rows_x, kv_head, offs_x < n_end, QCV, n_kv_heads, head_dim, HD_PAD, False)
            k_tile = _qe(kw8, kw4, kw2, kw1, ksc, QCK, HD_PAD, True)
        else:
            k_tile = _qc_load(k_cache, k_scales, tok_rows, kv_head, offs_n < n_end, QCK, n_kv_heads, head_dim, HD_PAD, True)

        scores = tl.dot(q_tile, k_tile) * scale
        valid = valid_row[:, None] & (offs_n[None, :] < n_end) & (offs_n[None, :] <= q_abs[:, None])
        if KEY_LO > 0:
            valid = valid & (offs_n[None, :] >= KEY_LO)
        scores = tl.where(valid, scores, -float("inf"))
        m_new, l_new, alpha, p = softmax_step(m, l, scores, False)     # masked scores are -inf: p = 0 there

        if PIPE:
            v_tile = _qe(vw8, vw4, vw2, vw1, vsc, QCV, HD_PAD, False)
        else:
            v_tile = _qc_load(v_cache, v_scales, tok_rows, kv_head, offs_n < n_end, QCV, n_kv_heads, head_dim, HD_PAD, False)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new
        l = l_new
        if PIPE:
            kw8 = nk8
            kw4 = nk4
            kw2 = nk2
            kw1 = nk1
            ksc = nksc
            vw8 = nv8
            vw4 = nv4
            vw2 = nv2
            vw1 = nv1
            vsc = nvsc

    if FINAL:
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        out_tile = _rot_h32(out_tile, h32, BLOCK_ROWS, HD_PAD)
        tl.store(out + q_base[:, None] + offs_d[None, :], out_tile, mask=valid_row[:, None] & d_mask[None, :])
    else:
        if split < num_splits:
            po_base = (pid * num_splits + split) * BLOCK_ROWS * HD_PAD
            tl.store(partial_o + po_base + rows[:, None] * HD_PAD + offs_d[None, :], acc)
            ml_base = (pid * num_splits + split) * BLOCK_ROWS * 2
            tl.store(partial_ml + ml_base + rows * 2, m)
            tl.store(partial_ml + ml_base + rows * 2 + 1, l)


@triton.jit
def _paged_attn_combine_kernel(
    partial_o,
    partial_ml,
    out,
    h32,
    num_splits,          # runtime
    q_len,               # runtime: only masks and address math
    ROT: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    ROWS_SUB: tl.constexpr,
    D_SUB: tl.constexpr,
    S_BLK: tl.constexpr,
    PREFILL: tl.constexpr,     # the prefill partials: grid (row block, head), base-2 log domain
    WIDE_INDEX: tl.constexpr,
):
    """Reduce the per-split partial accumulators, S_BLK splits per masked tile load. Grid axis 1 (decode) cuts the program's
    (BLOCK_ROWS, HD_PAD) tile into (ROWS_SUB, D_SUB) sub-tiles so that the serial walk over the splits runs on many CTAs."""
    pid = tl.program_id(0)
    D_CHUNKS: tl.constexpr = HD_PAD // D_SUB
    if PREFILL:
        bh = tl.program_id(1)
        rows = tl.arange(0, ROWS_SUB)
        row_q = pid * BLOCK_ROWS + rows
        batch = bh // n_q_heads
        q_head = bh - batch * n_q_heads
        valid_row = row_q < q_len
        pid = pid * tl.num_programs(1) + bh
        d_c = 0
    else:
        sub = tl.program_id(1)
        r_c = sub // D_CHUNKS
        d_c = sub - r_c * D_CHUNKS
        group_size = n_q_heads // n_kv_heads
        h_blocks = tl.cdiv(STRIDE * group_size, BLOCK_ROWS)
        h_block = pid % h_blocks
        bh = pid // h_blocks
        batch = bh // n_kv_heads
        kv_head = bh - batch * n_kv_heads
        rows = r_c * ROWS_SUB + tl.arange(0, ROWS_SUB)
        row_idx = h_block * BLOCK_ROWS + rows
        row_q = row_idx % STRIDE
        row_h_local = row_idx // STRIDE
        q_head = kv_head * group_size + row_h_local
        valid_row = (row_q < q_len) & (row_h_local < group_size)

    offs_d = d_c * D_SUB + tl.arange(0, D_SUB)
    d_mask = offs_d < head_dim
    if WIDE_INDEX:          # element offsets past 2^31
        base = (pid * num_splits).to(tl.int64)
        row = (batch * q_len + row_q).to(tl.int64)
    else:
        base = pid * num_splits
        row = batch * q_len + row_q

    offs_s = tl.arange(0, S_BLK)
    m_max = tl.full((ROWS_SUB,), -float("inf"), tl.float32)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((base + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask=s_mask[:, None], other=-float("inf"))
        m_max = tl.maximum(m_max, tl.max(m_s, axis=0))
    m_safe = tl.where(m_max == -float("inf"), 0.0, m_max)

    l_sum = tl.zeros((ROWS_SUB,), tl.float32)
    acc = tl.zeros((ROWS_SUB, D_SUB), tl.float32)
    for s0 in range(0, num_splits, S_BLK):
        sidx = s0 + offs_s
        s_mask = sidx < num_splits
        ml_idx = ((base + sidx)[:, None] * BLOCK_ROWS + rows[None, :]) * 2
        m_s = tl.load(partial_ml + ml_idx, mask=s_mask[:, None], other=-float("inf"))
        l_s = tl.load(partial_ml + ml_idx + 1, mask=s_mask[:, None], other=0.0)
        if PREFILL:
            w = tl.where(m_s == -float("inf"), 0.0, tl.exp2(m_s - m_safe[None, :]))
        else:
            w = tl.where(m_s == -float("inf"), 0.0, tl.exp(m_s - m_safe[None, :]))
        po_idx = (base + sidx)[:, None, None] * (BLOCK_ROWS * HD_PAD) + rows[None, :, None] * HD_PAD + offs_d[None, None, :]
        o_s = tl.load(partial_o + po_idx, mask=s_mask[:, None, None], other=0.0)
        acc += tl.sum(o_s * w[:, :, None], axis=0)
        l_sum += tl.sum(l_s * w, axis=0)

    out_tile = acc / tl.where(l_sum[:, None] == 0.0, 1.0, l_sum[:, None])
    if ROT:
        out_tile = _rot_h32(out_tile, h32, ROWS_SUB, D_SUB)   # 32-wide groups: D_SUB % 32 == 0
    out_base = (row * n_q_heads + q_head) * head_dim
    tl.store(out + out_base[:, None] + offs_d[None, :], out_tile, mask=valid_row[:, None] & d_mask[None, :])


def _combine(c, partial_o, partial_ml, ns_total, programs, stride, rows):
    _, q_len, n_q_heads, head_dim = c.q.shape
    rows_sub, d_sub = PP.combine_subtiles(rows, c.hd_pad, _ROCM)
    _paged_attn_combine_kernel[(programs, (rows // rows_sub) * (c.hd_pad // d_sub))](
        partial_o, partial_ml, c.out, c.h32, ns_total, q_len, c.qc[3] > 0, n_q_heads, c.n_kv_heads, head_dim, c.hd_pad, stride, rows,
        rows_sub, d_sub, 1 if _ROCM else 16, False, False, num_warps=4, num_stages=1)


def _split(c, programs, splits, ns_total, split_len, partial_o, partial_ml, stride, block_rows, block_n):
    k_scales, v_scales, qck, qcv = c.qc
    bsz, q_len, n_q_heads, head_dim = c.q.shape
    _paged_attn_decode_split_kernel[(programs, splits)](
        c.q, c.k_cache, c.v_cache, c.block_table, c.pool_seqlens, c.out, partial_o, partial_ml, k_scales, v_scales, c.h32,
        split_len, c.block_table.shape[1], ns_total, c.sess, c.sess is not None, qck, qcv, q_len, n_q_heads, c.n_kv_heads, c.k_cache.shape[1], head_dim, c.hd_pad,
        float(c.scale), ns_total == 1, stride, block_rows, block_n, c.key_lo, not torch.version.hip and qck > 0 and qcv > 0,
        num_warps = 4, num_stages = 1,
        **({"waves_per_eu": 2} if torch.version.hip else {}),     # gfx1151: head_dim 192 at 6 bit runs 1.6x faster, same bits
    )


# ---- prefill: many query rows per program ----------------------------------------------------------------

@triton.jit
def _pf_load(ptrs, nmask, dmask, PAD: tl.constexpr, MASKED: tl.constexpr):
    """fp16 K/V tile load: dmask guards the zero-padded head lanes (PAD), nmask the kv tail (MASKED)."""
    if PAD:
        if MASKED:
            return tl.load(ptrs, mask = nmask & dmask, other = 0.0)
        return tl.load(ptrs, mask = dmask, other = 0.0)
    if MASKED:
        return tl.load(ptrs, mask = nmask, other = 0.0)
    return tl.load(ptrs)


@triton.jit
def _paged_attn_prefill_inner(
    q_tile, acc, m, l,
    k_cache, v_cache, block_table_b,
    k_scales, v_scales,
    kv_head, offs_n_base, n_start, n_end,
    q_abs, valid_row,
    qk_scale_log2e,
    n_kv_heads: tl.constexpr,
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One pass over kv tiles [n_start, n_end). With MASKED = False the tiles are known to be visible to every row and all bounds/mask
    logic is skipped."""
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    for n0 in range(n_start, n_end, BLOCK_N):
        offs_n = n0 + offs_n_base
        page = offs_n // page_size
        page_off = offs_n - page * page_size
        if MASKED:
            phys = tl.load(block_table_b + page, mask = offs_n < n_end, other = 0)
        else:
            phys = tl.load(block_table_b + page)
        tok_rows = phys * page_size + page_off
        live = (offs_n < n_end) if MASKED else (offs_n >= 0)      # packed tiles always take a mask

        if QCK > 0:
            k_tile = _qc_load(k_cache, k_scales, tok_rows, kv_head, live, QCK, n_kv_heads, head_dim, HD_PAD, True)
        else:
            k_tile = _pf_load(k_cache + (((phys[None, :] * page_size + page_off[None, :]) * n_kv_heads + kv_head) * head_dim + offs_d[:, None]), offs_n[None, :] < n_end, d_mask[:, None], HD_PAD > head_dim, MASKED)

        scores = tl.dot(q_tile, k_tile) * qk_scale_log2e
        if MASKED:
            valid = valid_row[:, None] & (offs_n[None, :] < n_end) & (offs_n[None, :] <= q_abs[:, None])
            scores = tl.where(valid, scores, -float("inf"))
        m_new, l, alpha, p = softmax_step(m, l, scores, True)      # masked scores are -inf: p = 0 there

        if QCV > 0:
            v_tile = _qc_load(v_cache, v_scales, tok_rows, kv_head, live, QCV, n_kv_heads, head_dim, HD_PAD, False)
        else:
            v_tile = _pf_load(v_cache + (((phys[:, None] * page_size + page_off[:, None]) * n_kv_heads + kv_head) * head_dim + offs_d[None, :]), offs_n[:, None] < n_end, d_mask[None, :], HD_PAD > head_dim, MASKED)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m = m_new
    return acc, m, l


@triton.jit
def _paged_attn_prefill_kernel(
    q,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    out,
    partial_o,
    partial_ml,
    k_scales,
    v_scales,
    h32,
    num_splits,          # runtime: only enters the split-span arithmetic; IS_SPLIT gates the code
    IS_SPLIT: tl.constexpr,   # num_splits > 1: store partials for the combine pass
    QCK: tl.constexpr,
    QCV: tl.constexpr,
    q_len,               # runtime: chunk length varies per job; only masks and address math
    n_q_heads: tl.constexpr,
    n_kv_heads: tl.constexpr,
    num_pages_per_seq,   # runtime: block-table width can grow without recompiling
    page_size: tl.constexpr,
    head_dim: tl.constexpr,
    HD_PAD: tl.constexpr,      # power of two >= head_dim: tile width, zero-padded columns
    scale: tl.constexpr,
    WIDE_INDEX: tl.constexpr,  # int64 q/out/partial index math (element offsets past 2^31)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SLICE_BLOCKS,        # runtime: row-sliced grid (num_splits == 1), q blocks per slice, 0 = one q-block axis
):
    """FA2-style causal prefill: BLOCK_M query rows of one head per program; the kv tiles below the block's causal boundary take a
    maskless fast path, only the boundary and the sequence tail run with masking."""
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    split = tl.program_id(2)
    if SLICE_BLOCKS > 0:
        # grid (SLICE_BLOCKS, heads, slices): the programs launch in the order of sequential sub-calls over SLICE_BLOCKS * BLOCK_M
        # rows each (every program computes what it computes in one wide launch, bit for bit)
        pid_m = pid_m + split * SLICE_BLOCKS
        split = 0
        if pid_m * BLOCK_M >= q_len:
            return
    batch = bh // n_q_heads
    q_head = bh - batch * n_q_heads
    group_size = n_q_heads // n_kv_heads
    kv_head = q_head // group_size

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HD_PAD)
    d_mask = offs_d < head_dim
    valid_row = offs_m < q_len

    # q/out element offsets reach q_len * n_q_heads * head_dim, past int32 at ~64k rows for 32-head/256-dim geometry: widen the row
    # term. Conditional on the wrapper detecting a tensor past the boundary, so common geometries keep pure int32 index math
    if WIDE_INDEX:
        row64 = (batch * q_len + offs_m[:, None]).to(tl.int64)
    else:
        row64 = batch * q_len + offs_m[:, None]
    q_ptrs = q + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
    q_tile = tl.load(q_ptrs, mask = valid_row[:, None] & d_mask[None, :], other = 0.0)
    if QCK > 0:
        q_tile = _rot_h32(q_tile, h32, BLOCK_M, HD_PAD)

    total_k_len = tl.load(cache_seqlens + batch) + q_len
    q_abs = total_k_len - q_len + offs_m
    qk_scale_log2e = scale * 1.4426950408889634

    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l = tl.full((BLOCK_M,), 0.0, tl.float32)
    acc = tl.zeros((BLOCK_M, HD_PAD), tl.float32)
    offs_n_base = tl.arange(0, BLOCK_N)
    block_table_b = block_table + batch * num_pages_per_seq

    # Rows of this block attend to kv [0, n_hi); tiles strictly below the smallest causal boundary in the block need no masking. With
    # num_splits > 1 the range is further divided across programs and reduced in a second pass (grid-quantization fix: SM counts rarely
    # divide the program count, and at 1 block/SM a partial trailing wave of full-length programs costs up to a third of the runtime)
    q_abs_min = total_k_len - q_len + pid_m * BLOCK_M
    n_hi = tl.minimum(q_abs_min + BLOCK_M, total_k_len)
    if IS_SPLIT:
        span = tl.cdiv(tl.cdiv(n_hi, num_splits), BLOCK_N) * BLOCK_N
        s_lo = split * span
        s_hi = tl.minimum(s_lo + span, n_hi)
    else:
        s_lo = 0
        s_hi = n_hi

    n_full = tl.maximum(((q_abs_min + 1) // BLOCK_N) * BLOCK_N, 0)
    acc, m, l = _paged_attn_prefill_inner(
        q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head, offs_n_base, s_lo,
        tl.minimum(n_full, s_hi), q_abs, valid_row, qk_scale_log2e, n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, False, BLOCK_N)
    acc, m, l = _paged_attn_prefill_inner(
        q_tile, acc, m, l, k_cache, v_cache, block_table_b, k_scales, v_scales, kv_head, offs_n_base, tl.maximum(n_full, s_lo),
        s_hi, q_abs, valid_row, qk_scale_log2e, n_kv_heads, page_size, head_dim, HD_PAD, QCK, QCV, True, BLOCK_N)

    if IS_SPLIT:
        # partial_o offsets reach programs * num_splits * BLOCK_M * head_dim: widen
        if WIDE_INDEX:
            pid_lin = ((pid_m * tl.num_programs(1) + bh) * num_splits + split).to(tl.int64)
        else:
            pid_lin = (pid_m * tl.num_programs(1) + bh) * num_splits + split
        po_base = pid_lin * BLOCK_M * HD_PAD
        tl.store(partial_o + po_base + tl.arange(0, BLOCK_M)[:, None] * HD_PAD + offs_d[None, :], acc)
        ml_base = pid_lin * BLOCK_M * 2
        tl.store(partial_ml + ml_base + tl.arange(0, BLOCK_M) * 2, m)
        tl.store(partial_ml + ml_base + tl.arange(0, BLOCK_M) * 2 + 1, l)
    else:
        out_tile = acc / tl.where(l[:, None] == 0.0, 1.0, l[:, None])
        if QCV > 0:
            out_tile = _rot_h32(out_tile, h32, BLOCK_M, HD_PAD)
        out_ptrs = out + ((row64 * n_q_heads + q_head) * head_dim + offs_d[None, :])
        tl.store(out_ptrs, out_tile, mask = valid_row[:, None] & d_mask[None, :])


def _timed(fn) -> float:
    start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def _stage_window(c, kd, vd, pages):
    """the referenced window dequantized once into the contiguous scratch (+ the exact KVWIN rows)"""
    page = c.k_cache.shape[1]
    dequant_cache_paged_window(c.k_cache, c.qc[0], kd, c.v_cache, c.qc[1], vd, c.cache_seqlens, c.block_table, page, c.q.shape[1])
    if c.ring is not None:
        stage_patch(c, kd, vd, pages * page)


def _tiles(c, qc_bits):
    by_width = _PF_TILES
    if not _ROCM and torch.cuda.get_device_capability(c.q.device)[0] >= 10:
        by_width = ((128, 32, 8, 2), *by_width[1:])          # Blackwell prefers narrower kv tiles (167 vs 153 TFLOPS, RTX 5090, BN 32 vs 64)
    return PP.prefill_tiles(c.hd_pad, by_width, qc_bits)


def _prefill_launch(c, grid, splits, partial_o, partial_ml, wide_index, slice_blocks, block_m, block_n, num_warps):
    """launch(num_stages) of the prefill kernel with its compiler options"""
    bsz, q_len, n_q_heads, head_dim = c.q.shape
    # packed-cache kernels: left alone, ptxas caps them low and spills (4 / 6 bit run at 0.83-0.95x; 8 bit head_dim 128 adds 1.3 GiB of
    # driver local memory on a 3090). 255 = no cap; same outputs; 4 bit at head_dim 512 is 5 % faster left alone. EXL3_QC_PF_MAXNREG overrides (0 = compiler default)
    maxnreg = int(os.environ.get("EXL3_QC_PF_MAXNREG", "255" if c.qc is not None and (c.hd_pad < 512 or c.qck + c.qcv >= 12) else "0"))
    # the ROCm Triton backend has no maxnreg launch option (it raises on the unknown keyword)
    opts = {"maxnreg": maxnreg} if maxnreg and not torch.version.hip else {}
    if torch.version.hip and c.qc is None and c.hd_pad <= 256:
        # gfx1151: the 128-row tile sits at the 256-VGPR cap and spills; waves_per_eu=2 changes the allocation, not the math
        # (bit-identical): hd256 24q/4kv 4096-row chunk +7 % (21 -> 22.8 TFLOPS at 32K past), hd128 32q/4kv +45 % (19.7 -> 28.5)
        opts["waves_per_eu"] = _pf_waves_per_eu

    def launch(ns):
        _paged_attn_prefill_kernel[grid](
            c.q, c.k_cache, c.v_cache, c.block_table, c.cache_seqlens, c.out, partial_o, partial_ml, c.k_scales, c.v_scales, c.h32,
            splits, splits > 1, c.qck, c.qcv, q_len, n_q_heads, c.n_kv_heads, c.block_table.shape[1], c.k_cache.shape[1], head_dim,
            c.hd_pad, float(c.scale), wide_index, block_m, block_n, slice_blocks,
            num_warps=num_warps, num_stages=ns, **opts,
        )

    return launch


def _prefill_combine(c, partial_o, partial_ml, splits, q_blocks, block_m, wide_index):
    bsz, q_len, n_q_heads, head_dim = c.q.shape
    _paged_attn_combine_kernel[(q_blocks, bsz * n_q_heads)](
        partial_o, partial_ml, c.out, c.h32, splits, q_len, c.qcv > 0, n_q_heads, c.n_kv_heads, head_dim, c.hd_pad, 1, block_m,
        block_m, c.hd_pad, 1, True, wide_index, num_warps=8, num_stages=1,
    )


_KIT = SimpleNamespace(o=get_ops("torch"), on=torch.cuda.device, min_blocks=4 if _ROCM else 1, row_layout=functools.partial(PP.decode_row_layout, pad_stride=_ROCM),
                       native_route=qdec.route, split=_split, ring_part=ring_split, combine=_combine,
                       stage_window=_stage_window, window_kernel=_window_kernel, tiles=_tiles, row_slice=lambda: _pf_row_slice,
                       prefill_launch=_prefill_launch, prefill_combine=_prefill_combine, timed=_timed)


paged_attn_triton_decode = PG.entry(_KIT, PG.decode)        # decode: q_len <= 16 (tensor-core qdec kernels first)
paged_attn_triton_prefill = PG.entry(_KIT, PG.prefill)
