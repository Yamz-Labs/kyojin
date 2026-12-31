# SPDX-License-Identifier: MIT
"""Host side of paged attention over the packed KV cache, written once: route and split plan, partial buffers, ring window, combine, the prefill
staging scratch, row passes and the pipeline-stage pick. A backend passes `kit`: o (OpTable), on(device) (launch context), its device table
behind row_layout / tiles / row_slice / min_blocks, and its launches. `c` is the call: the arguments of the entry plus what the plan adds."""
from __future__ import annotations

import functools
import math
import os
from types import SimpleNamespace

from kyojin_core.backends import caps
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import packed_plan as PP
from kyojin_core.kv.qc_rows import h32


@functools.lru_cache(maxsize=None)
def h32_unit(device):
    """kv/qc_rows.h32 orthonormal, fp16: the q prologue / o epilogue rotation of the packed kernels"""
    o = get_ops("torch")
    return o.contiguous(o.cast(h32(device) / 32 ** 0.5, "float16"))


# ------------------------------------------------------------------ prefill staging scratch
# EXL3_QC_STAGING selects how quantized caches feed the attention kernels:
#   0 = no staging: online dequant inside the prefill and decode kernels. Lowest memory (no
#       staging scratch is ever allocated or reserved during autosplit) but prefill pays the
#       in-kernel expansion cost (~6-26% on the kernel depending on bitrate)
#   1 = prefill staging (default): prefill dequantizes the referenced cache window once into a
#       shared fp16 scratch sized for the full cache at bsz 1 and runs the fp16 kernel over it;
#       decode stays online. The scratch is allocated on first use -- the autosplit measuring
#       pass triggers it, so the space is reserved at load time
STAGING = int(os.environ.get("EXL3_QC_STAGING", "1"))

# Query-length threshold for the prefill staging pass at EXL3_QC_STAGING=1: below it the direct
# path reads less gmem (short trailing chunks over long contexts, low bitrates)
TWO_PASS_MIN_Q = int(os.environ.get("EXL3_QC_PF_TWO_PASS_MIN_Q", "256"))

# The staging scratch holds the fp16 copy of the whole referenced window (2 x pages x page_size x kv heads x head_dim x 2 bytes):
# 2 GiB at 245K tokens on Qwen3.8 27B, more than a full 24 GB card has left beside the weights and the cache. Its page count is
# rounded up to a multiple of STAGE_ROUND pages (never above the former power of two), and a scratch that is over the VRAM
# margin (STAGE_MARGIN_MB) or that the allocator cannot give makes that call take the direct path
# (in-kernel dequant, no scratch), so a long prompt is served instead of failing.
STAGE_ROUND = 64
STAGE_MARGIN_MB = 256


def stage_pages(n_pages: int) -> int:
    return PP.stage_pages(n_pages, STAGE_ROUND)


def stage_short(nbytes: int, device) -> bool:
    """True when the scratch would leave less than STAGE_MARGIN_MB of allocatable memory: the allocation can succeed and starve the next op
    of the layer (Q27 245K k6v6: a 2 GiB scratch on 1.5 GiB of headroom OOMed the FA2 call right after it); the caller takes the direct path
    (in-kernel dequant, no scratch) instead"""
    if STAGE_MARGIN_MB <= 0:
        return False
    try:
        return nbytes > caps.alloc_free_bytes(device) - (STAGE_MARGIN_MB << 20)
    except Exception:                                    # no device to ask: nothing to protect
        return False


def stage_buffers(n_pages: int, page_size: int, n_kvh: int, head_dim: int, device):
    """(kd, vd) fp16 staging scratch for a window of n_pages, or None = the caller takes the direct path (out of memory or short of VRAM)"""
    o = get_ops("torch")
    pages = stage_pages(n_pages)
    shape = (pages, page_size, n_kvh, head_dim)
    if stage_short(2 * pages * page_size * n_kvh * head_dim * 2, device):
        return None
    try:
        return o.empty(shape, "float16", device), o.empty(shape, "float16", device)
    except o.xp.OutOfMemoryError:
        return None


# ------------------------------------------------------------------ pipeline stages of the in-kernel dequant
# The in-loop dequant leaves the prefill kernel near the register cliff, and which side of it a given (bits, head_dim, arch) point
# lands on flips between one and two stages (measured spans -75%..+85% with no usable static rule, and 4090/5090 disagree per point).
# Measure both once per kernel family -- the key is all launch constants, so this settles after one prefill per family -- and cache
# the winner. EXL3_QC_PREFILL_NS=1/2 forces a stage count for A/B testing (read once at import)
_STAGES = {}
_STAGES_FORCED = int(os.environ.get("EXL3_QC_PREFILL_NS", "0") or "0")


def pick_stages(key, launch, q_len: int, default: int, timed) -> int:
    """timed(fn) -> the device time of fn(). Both candidates write the same output, so the timing launches are real work; a chunk under 256
    rows cannot rank them: `default`, not cached"""
    if _STAGES_FORCED:
        return _STAGES_FORCED
    if key not in _STAGES:
        if q_len < 256:
            return default

        def cost(n):
            launch(n)                                    # compile + warm up
            return timed(lambda: [launch(n) for _ in range(3)])

        _STAGES[key] = min((2, 1), key=cost)
    return _STAGES[key]


# ------------------------------------------------------------------ split-K pieces every packed route shares
def partials(n: int, width: int, ref, alloc=None):
    """the split-K partial buffers of n rows: (sums [n * width], (max, weight) [n * 2]), fp32. alloc(name, size) reuses a backend's buffers"""
    o = get_ops("torch")
    alloc = alloc or (lambda name, size: o.empty((size,), "float32", ref))
    return alloc("po", n * width), alloc("pml", n * 2)


def pool_window(cache_seqlens, ring):
    """(row counts the pool pass reads, first key it attends, extra partials). KVWIN: the pool pass attends [S, q-W] (causal bound shifted by
    W, sinks cut at S) and the fp16 ring pass is one more partial in the slot after the pool splits"""
    return (cache_seqlens, 0, 0) if ring is None else (cache_seqlens - ring.cfg.W, ring.cfg.S, 1)


def row_passes(q, out, fits, run):
    """more query rows than one pass of a kernel holds (accumulator budget: 4 tokens at GQA 12, hd 256): row chunks of the largest n that
    fits(n), each a smaller verify at the shifted position (the general split kernels cost 15-20x more at 128K).
    run(q rows, first row, out rows or None for a batch) -> output or None"""
    o = get_ops("torch")
    bsz, q_len = q.shape[0], q.shape[1]
    n = next((n for n in range(q_len - 1, 0, -1) if fits(n)), 0)
    if not n:
        return None
    if out is None:
        out = o.empty(q.shape, q.dtype, q)
    for i0 in range(0, q_len, n):
        m = min(n, q_len - i0)
        oc = run(o.contiguous(q[:, i0:i0 + m]) if bsz > 1 else q[:, i0:i0 + m], i0, None if bsz > 1 else out[:, i0:i0 + m])
        if oc is None:
            return None
        if bsz > 1:
            out[:, i0:i0 + m] = oc
    return out


def _start(c, kind: str):
    """entry checks, the default scale; -> the call's shape"""
    bsz, q_len, n_q_heads, head_dim = c.q.shape
    PP.check_paged_call(kind, n_q_heads, c.n_kv_heads, head_dim, q_len if kind == "decode" else 0)
    if c.scale is None:
        c.scale = 1.0 / math.sqrt(head_dim)
    c.hd_pad = PP.pow2_ceil(head_dim)                    # tile width; non-power-of-two dims are zero-padded
    return bsz, q_len, n_q_heads, head_dim


# ------------------------------------------------------------------ decode: split-K over the keys, one combine
# a route = (programs, rows, splits = (splits, keys per split), launch(n_partials, split_len, sums, maxs), ring(sums, maxs, n_partials),
#            combine(sums, maxs, n_partials), width of a partial row, alloc of the partial buffers, writes_out: one split writes out)
def decode(kit, c):
    """Causal flash-decoding over the packed paged cache: the kv sequence is split across programs (sized from the block table, so no host
    sync on cache_seqlens) and reduced in a second pass. GQA sibling q heads share K/V tiles within a program."""
    _start(c, "decode")
    c.h32 = h32_unit(c.q.device)
    c.pool_seqlens, c.key_lo, c.extra = pool_window(c.cache_seqlens, c.ring)
    out = _native(kit, c)
    return out if out is not None else _run(kit, c, _split_route(kit, c))


def _kv_bound(c) -> int:
    return PP.kv_bound(c.block_table.shape[1], c.k_cache.shape[1], c.q.shape[1], c.max_kv_len)


def ends(kit, c, r, stride):
    """`r` closed by the kit's own ring partial and combine: rows of a program `stride` apart, padded columns"""
    r.width, r.alloc = c.hd_pad, None
    programs, rows = r.programs, r.rows
    r.ring = lambda po, pml, ns: kit.ring_part(c, po, pml, ns, programs, stride, rows)
    r.combine = lambda po, pml, ns: kit.combine(c, po, pml, ns, programs, stride, rows)
    return r


def _native(kit, c):
    """kit.native_route, the tensor-core route: a route, None (the split kernel of the kit takes the call) or, when the call has more query rows
    than one pass holds, its row predicate -> smaller passes (row_passes)"""
    r = kit.native_route(kit, c, _kv_bound(c))
    if r is None:
        return None
    if not callable(r):
        return _run(kit, c, r)

    def part(q, i0, out):
        sub = SimpleNamespace(**dict(vars(c), q=q, out=out, cache_seqlens=c.cache_seqlens + i0 if i0 else c.cache_seqlens))
        sub.pool_seqlens = pool_window(sub.cache_seqlens, sub.ring)[0]
        return _native(kit, sub)

    return row_passes(c.q, c.out, r, part)


def _split_route(kit, c):
    """the split kernel of the kit, any shape"""
    bsz, q_len, n_q_heads, _ = c.q.shape
    stride, rows, h_blocks = kit.row_layout(q_len, n_q_heads // c.n_kv_heads, c.hd_pad)
    programs, block_n = bsz * c.n_kv_heads * h_blocks, 64          # K + V tiles of packed codes in shared memory, one pipeline stage
    splits = PP.paged_decode_splits(caps.units(c.q.device), programs, _kv_bound(c), block_n, kit.min_blocks)
    launch = lambda ns, split_len, po, pml: kit.split(c, programs, ns - c.extra, ns, split_len, po, pml, stride, rows, block_n)
    return ends(kit, c, SimpleNamespace(programs=programs, rows=rows, splits=splits, launch=launch, writes_out=True), stride)


def _run(kit, c, r):
    splits, split_len = r.splits
    ns = splits + c.extra
    single = r.writes_out and ns == 1
    if c.out is None:
        c.out = kit.o.empty(c.q.shape, c.q.dtype, c.q)
    po, pml = (c.q, c.q) if single else partials(r.programs * ns * r.rows, r.width, c.q, r.alloc)   # q: unused
    with kit.on(c.q.device):
        r.launch(ns, split_len, po, pml)
        if c.ring is not None:
            r.ring(po, pml, ns)
        if not single:
            r.combine(po, pml, ns)
    return c.out


# ------------------------------------------------------------------ prefill: many query rows per program
def _stage(kit, c) -> bool:
    """Two-pass quantized-cache prefill: dequantize the referenced window once into a compact fp16 scratch and run the fp16 kernel over it.
    In-kernel dequant re-expands every kv tile once per (q block x sibling q head) -- measured 6-26% slower than fp16 depending on bitrate,
    unrecoverable by tile/stage tuning -- while the one-shot dequant pass costs ~2% of the kernel and the fp16 kernel runs at full speed.
    Compute-bound chunks only; short query batches stay on the direct path, which reads less gmem. The scratch is a per-call transient sized to
    the referenced window: the block-table span (a job's pages, not the cache pool), narrowed further when the caller bounds the past length,
    and rounded up in pages so the allocator sees a handful of distinct sizes"""
    bsz, q_len, _, head_dim = c.q.shape
    if STAGING != 1 or q_len < (TWO_PASS_MIN_Q if c.ring is None else min(TWO_PASS_MIN_Q, 17)):
        return False
    o, page_size = kit.o, c.k_cache.shape[1]
    pages = c.block_table.shape[1]
    if c.max_kv_len is not None:
        pages = min(pages, PP.cdiv(c.max_kv_len + q_len, page_size))
    stage = stage_buffers(bsz * pages, page_size, c.n_kv_heads, head_dim, c.q.device)
    if stage is None:
        return False
    if c.max_kv_len is not None:
        c.block_table = o.contiguous(c.block_table[:, :pages])
    kit.stage_window(c, *stage, pages)
    c.k_cache, c.v_cache = stage
    c.block_table = o.arange(0, bsz * pages, c.q.device, o.dtype("int32")).reshape(bsz, pages)
    c.qc = None
    return True


def window_prefill(kit, c):
    """The staged window (one sequence, contiguous fp16) through the vendor attention of the card, or None: the fp16 kernel of the kit runs.
    kit.window_kernel(head_dim) -> None or: attend(q, k, v, scale, out) -> False when it declines (causal, aligned bottom-right), rows = query rows
    per call (0: all), per_group(past, head_dim, n_q_heads, n_kv_heads) = one call per kv head group, reads_past = it is worth a host sync when the
    caller gives no past length. Every call sees the keys up to its own last row, so the cut changes no key a row reads."""
    bsz, q_len, n_q_heads, head_dim = c.q.shape
    w = kit.window_kernel(head_dim) if bsz == 1 else None
    if w is None or (c.max_kv_len is None and not w.reads_past):
        return None
    past = c.max_kv_len if c.max_kv_len is not None else int(c.cache_seqlens[0].item())
    k, v = (x.view(1, -1, c.n_kv_heads, head_dim) for x in (c.k_cache, c.v_cache))
    groups = c.n_kv_heads if w.per_group(past, head_dim, n_q_heads, c.n_kv_heads) else 1
    nq, nk, step = n_q_heads // groups, c.n_kv_heads // groups, w.rows or q_len
    for g in range(groups):
        for s in range(0, q_len, step):
            e = min(q_len, s + step)
            q, out = (x[:, s:e, g * nq:(g + 1) * nq] for x in (c.q, c.out))
            if not w.attend(q, *(x[:, :past + e, g * nk:(g + 1) * nk] for x in (k, v)), c.scale, out):
                return None
    return c.out


def prefill(kit, c):
    """Causal prefill (large q_len) attention over the packed paged cache."""
    bsz, q_len, n_q_heads, head_dim = _start(c, "prefill")
    o = kit.o
    c.out = o.empty(c.q.shape, c.q.dtype, c.q)
    c.h32 = h32_unit(c.q.device)
    c.k_scales, c.v_scales, c.qck, c.qcv = c.qc
    if _stage(kit, c):
        c.k_scales, c.v_scales, c.qck, c.qcv, c.h32 = c.q, c.q, 0, 0, c.q          # the fp16 kernel: unused
        out = window_prefill(kit, c)
        if out is not None:
            return out
    block_m, block_n, warps, stages = kit.tiles(c, None if c.qc is None else c.qck + c.qcv)
    q_blocks = PP.cdiv(q_len, block_m)
    programs = q_blocks * bsz * n_q_heads
    bound = PP.kv_bound(c.block_table.shape[1], c.k_cache.shape[1], q_len, c.max_kv_len)
    splits = PP.prefill_splits(bound, programs, caps.units(c.q.device), block_m, c.hd_pad)
    po, pml = partials(programs * splits * block_m, c.hd_pad, c.q) if splits > 1 else (c.q, c.q)   # q: unused
    grid, slice_blocks = PP.prefill_grid(q_blocks, bsz * n_q_heads, splits, kit.row_slice(), block_m)
    # int64 index math only when an element offset can actually cross 2^31 (q/out, or the fp32 partial buffer)
    wide = max(bsz * q_len * n_q_heads * head_dim, programs * splits * block_m * c.hd_pad) >= 1 << 31
    with kit.on(c.q.device):
        launch = kit.prefill_launch(c, grid, splits, po, pml, wide, slice_blocks, block_m, block_n, warps)
        if c.qc is not None:
            key = (c.q.device.index, head_dim, c.qck, c.qcv, block_m, block_n, warps)
            stages = pick_stages(key, launch, q_len, stages, kit.timed)
        launch(stages)
        if splits > 1:
            kit.prefill_combine(c, po, pml, splits, q_blocks, block_m, wide)
    return c.out


# ------------------------------------------------------------------ the two public entries of a kit
def _check(name: str, tensor, dtype: str | None) -> None:
    if not caps.on_accel(tensor):
        raise ValueError(f"{name} must be a CUDA tensor")
    if dtype is not None and tensor.dtype != get_ops("torch").dtype(dtype):
        raise ValueError(f"{name} must have dtype {dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def entry(kit, run):
    """`run` (decode / prefill) as a call of the kit. q [bsz, q_len, n_q_heads, head_dim] fp16; k_cache / v_cache [pages, page_size, words]
    int32; block_table [bsz, pages per sequence]; cache_seqlens [bsz] = rows before this call's q_len, which are already written;
    qc = (k_scales, v_scales, k_bits, v_bits); ring (KVWIN, a KVWinCtx): decode attends [S, q-W] of the pool and the fp16 ring partial for
    the sinks + window, the prefill staging scratch gets the exact sinks / window / chunk rows; sess (decode): int64 [bsz, 4], the elements from
    k_cache / k_scales / v_cache / v_scales to each sequence's own store (backends/torch_static_store.session_table)"""
    def call(q, k_cache, v_cache, block_table, cache_seqlens, *, qc: tuple, n_kv_heads: int, softmax_scale: float | None = None,
             max_kv_len: int | None = None, ring=None, sess=None):
        _check("q", q, "float16")
        _check("block_table", block_table, None)
        _check("cache_seqlens", cache_seqlens, None)
        return run(kit, SimpleNamespace(q=q, k_cache=k_cache, v_cache=v_cache, block_table=block_table, cache_seqlens=cache_seqlens, qc=qc,
                                        n_kv_heads=n_kv_heads, scale=softmax_scale, max_kv_len=max_kv_len, ring=ring, sess=sess, out=None))
    return call
