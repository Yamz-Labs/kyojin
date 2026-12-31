# SPDX-License-Identifier: MIT
"""Split-K full-context MLA decode on the gfx11 WMMA (mla_dec_wmma.hip): T query rows, H heads, latent cache k_buf [CAP, DA + DR],
row t attends [0, pos[t] + 1). Capture-safe (device pos, fixed grid). The kernel writes split partials (Triton mla_full_decode layout);
idle splits (short contexts) only write m = -inf, so the merge here masks them. Not applicable (no ROCm, arch not gfx11, library
missing): one log line at load and callers keep the Triton path; shapes outside the kernel return None per call (no log)."""
from __future__ import annotations

import ctypes
import math

import torch

from kyojin_core.backends import caps
from kyojin_core.backends.triton_row_ops import alloc_splits, merge_splits

from . import bind, cached_lib, launch

SPLITS = 80          # key splits per (row, head group): grid = SPLITS x H / (16 x heads groups per program) x T
MIN_CHUNK = 256      # smallest split in keys: short contexts use fewer splits (the others stay idle)
SPARSE_MIN_CHUNK = 16  # block-selected keys (DSA top-k, a few thousand keys per row): splits from the L2 rule below
# block-selected calls of up to this many rows (decode / verify) size their key splits as one row, so a verify row is bitwise the
# same token decoded alone (the L2 rule divides by T: 4 rows got fewer, longer splits than T=1)
ROW_EXACT_MAX_T = 8
_L2 = []


def _sparse_splits(T: int, H: int, da: int) -> int:
    """key splits for block-selected decode: fp32 partials of all rows ~ the device L2 (they are written then merged from L2; more
    splits only add per-program latency, fewer leave the GPU idle)"""
    if not _L2:
        _L2.append(int(getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "L2_cache_size", 0)) or (2 << 20))
    return max(1, round(_L2[0] / (T * H * da * 4)))

_LIB = []
_API = 3
_KIND = {torch.float16: 0, torch.bfloat16: 1}


def _bind(lib):
    api = int(lib.mla_dec_api())
    if api != _API:
        raise RuntimeError(f"library API {api}, expected {_API} (rebuild)")
    bind(lib, mla_dec_launch="PPPPPPIIIIIILILFIPLP", mla_sparse_dec_launch="PPPPPLIIIPPPIIIIIILILFIIPLP")
    if hasattr(lib, "mla_window_dec_launch"):
        bind(lib, mla_window_dec_launch="PPPPPPIIIIIILILFIIPLP")
    bind(lib, mla_dec_rows_launch="PPPPPPPIIIIIILILFIIPLP", mla_sparse_dec_rows_launch="PPPPPPLIIIPPPIIIIIILILFIIPLP")


def _lib():
    if not _LIB and torch.cuda.is_available() and getattr(torch.version, "hip", None):
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0]
        if not arch.startswith("gfx11"):               # before cached_lib: no build attempt on another arch
            print(f"[kyojin] MLA full decode: Triton path (arch {arch or '?'} is not gfx11)", flush=True)
            _LIB.append(None)
    return cached_lib(_LIB, "libmla_dec_wmma.so", _bind, label="MLA full decode")


def supported(q, k_buf, pos, da, ks=None) -> bool:
    """16-bit cache in the q dtype, or (ks given) the q8 cache: int8 codes + fp16 scales [CAP, DA / 64 + (DR > 0)], DR in {0, 64, 128}"""
    T, H, D = q.shape
    dr = D - da
    if ks is None:
        cache = q.dtype == k_buf.dtype
    else:
        cache = (k_buf.dtype == torch.int8 and dr % 64 == 0 and caps.rope_width(dr) and ks.dtype == torch.float16 and ks.dim() == 2 and ks.is_cuda
                 and ks.shape[0] >= k_buf.shape[0] and ks.shape[1] == da // 64 + (1 if dr else 0) and ks.stride(1) == 1)
    return (q.is_cuda and cache and q.dtype in _KIND and da in (256, 512) and caps.rope_width(dr) and H % 16 == 0
            and k_buf.dim() == 2 and k_buf.shape[1] == D and k_buf.stride(1) == 1 and k_buf.stride(0) % 8 == 0
            and q.stride(2) == 1 and q.stride(1) % 8 == 0 and q.stride(0) % 8 == 0 and q.data_ptr() % 16 == 0 and k_buf.data_ptr() % 16 == 0
            and pos.dtype == torch.int64 and pos.is_contiguous() and pos.numel() >= T)


def _ks(ks):
    return (ks, ks.stride(0)) if ks is not None else (None, 0)


def _run(q, run, sinks, da, sp):
    """allocate the split partials, run(pm, pl, pa), merge -> [T, H, DA]"""
    T, H, _ = q.shape
    pm, pl, pa = alloc_splits(T, H, sp, da, q.device)
    run(pm, pl, pa)
    return merge_splits(pm, pl, pa, sinks, q.dtype)


def _decode(q, k_buf, pos, scale: float, sinks, da: int, sp: int, minch: int, ks=None, window: int = 0):
    """the kernel with explicit key splits / smallest split (and optional sliding window > 0); None when the call is not covered"""
    lib = _lib()
    if not supported(q, k_buf, pos, da, ks) or lib is None or (window > 0 and not hasattr(lib, "mla_window_dec_launch")):
        return None
    T, H, D = q.shape
    ksp, sks = _ks(ks)
    if window > 0:
        return _run(q, lambda pm, pl, pa: launch(
            lib.mla_window_dec_launch, q, k_buf, pos, pm, pl, pa, _KIND[q.dtype], da, D - da, H, T, sp,
            q.stride(0), q.stride(1), k_buf.stride(0), float(scale) * math.log2(math.e), minch, int(window), ksp, sks), sinks, da, sp)
    return _run(q, lambda pm, pl, pa: launch(
        lib.mla_dec_launch, q, k_buf, pos, pm, pl, pa, _KIND[q.dtype], da, D - da, H, T, sp,
        q.stride(0), q.stride(1), k_buf.stride(0), float(scale) * math.log2(math.e), minch, ksp, sks), sinks, da, sp)


def mla_decode(q, k_buf, pos, scale: float, sinks, da: int, ks=None, window: int = 0):
    """q [T, H, DA + DR] (fp16 / bf16), k_buf [CAP, DA + DR] in the q dtype or int8 codes with ks (q8 cache), pos int64 [T] (device)
    -> [T, H, DA] in q.dtype, or None when not covered."""
    return _decode(q, k_buf, pos, scale, sinks, da, SPLITS, MIN_CHUNK, ks, window=window)


def window_decode(q, k_buf, pos, window: int, scale: float, sinks, da: int, ks=None):
    """q [T, H, DA + DR] (fp16 / bf16), k_buf [CAP, DA + DR] in the q dtype or int8 codes with ks (q8 cache), pos int64 [T] (device),
    window > 0 -> [T, H, DA] in q.dtype (attends [max(0, pos[t] - window + 1), pos[t]]), or None when not covered."""
    if window <= 0:
        return None
    sp = max(1, min(SPLITS, (int(window) + 63) // 64))
    return _decode(q, k_buf, pos, scale, sinks, da, sp, 16, ks=ks, window=int(window))


def _selection_ok(q, top_p, valid_p, kpool: int) -> bool:
    T = q.shape[0]
    return (kpool >= 1 and (kpool & (kpool - 1)) == 0 and kpool <= 64 and top_p.dtype == torch.int64
            and valid_p.dtype in (torch.bool, torch.uint8, torch.int8) and top_p.dim() == 2 and top_p.shape[0] == T and top_p.shape == valid_p.shape
            and top_p.stride(1) == 1 and valid_p.is_contiguous() and top_p.stride(0) == valid_p.stride(0))


def _fit_splits(ntop: int, kpool: int, sp: int, minch: int) -> tuple[int, int]:
    """(splits, smallest split) with every split inside the kernel's block table"""
    keys = (ntop + 1) * kpool
    maxch = 510 * kpool // 16 * 16                   # the kernel's per-split block table holds 512 blocks
    minch = min(minch, maxch)
    return (-(-keys // maxch) if -(-keys // sp) > maxch else sp), minch


def _sparse(q, k_buf, top_p, valid_p, pos, kpool: int, select_tail: bool, scale: float, sinks, da: int, sp: int, minch: int, nhg: int = 0,
            ks=None):
    """block-selected keys with explicit key splits / smallest split; None when the call is not covered"""
    if not (supported(q, k_buf, pos, da, ks) and _selection_ok(q, top_p, valid_p, kpool)) or _lib() is None:
        return None
    T, H, D = q.shape
    ntop = int(top_p.shape[1])
    sp, minch = _fit_splits(ntop, kpool, sp, minch)
    ksp, sks = _ks(ks)
    return _run(q, lambda pm, pl, pa: launch(
        _lib().mla_sparse_dec_launch, q, k_buf, pos, top_p if ntop else pos, valid_p if ntop else pos, top_p.stride(0), ntop, kpool.bit_length() - 1,
        int(bool(select_tail)), pm, pl, pa, _KIND[q.dtype], da, D - da, H, T, sp, q.stride(0), q.stride(1),
        k_buf.stride(0), float(scale) * math.log2(math.e), minch, nhg, ksp, sks), sinks, da, sp)


def sparse_decode(q, k_buf, top_p, valid_p, pos, kpool: int, select_tail: bool, scale: float, sinks, da: int, ks=None):
    """q [T, H, DA + DR] (fp16 / bf16), k_buf [CAP, DA + DR] in the q dtype or int8 codes with ks (q8 cache), top_p int64 [T, N_TOP] selected blocks of kpool keys, valid_p [T, N_TOP],
    pos int64 [T] -> [T, H, DA] in q.dtype (the selected blocks plus each row's current partial block), or None when not covered."""
    T = q.shape[0]
    rows = 1 if T <= ROW_EXACT_MAX_T else T          # verify rows: the key splits of a one-row call, so each row's partition (and rounding) is T=1's
    return _sparse(q, k_buf, top_p, valid_p, pos, kpool, select_tail, scale, sinks, da, _sparse_splits(rows, q.shape[1], da), SPARSE_MIN_CHUNK,
                   ks=ks)


def rows_supported(q, k_bufs, kss, pos, da) -> bool:
    """every cache is one the single-cache launch takes, all with one dtype, width and row stride"""
    k0, s0 = k_bufs[0], kss[0]
    return _lib() is not None and hasattr(_lib(), "mla_dec_rows_launch") and all(
        supported(q, k, pos, da, s) and k.dtype == k0.dtype and k.shape[1] == k0.shape[1] and k.stride(0) == k0.stride(0)
        and (s is None) == (s0 is None) and (s is None or s.stride(0) == s0.stride(0)) for k, s in zip(k_bufs, kss))


def decode_rows(q, k_buf, ks, base, pos, scale: float, sinks, da: int, *, window: int = 0, sel=None, rows_each: int = 1):
    """the rows of several caches in one launch -> [T, H, DA]: row t reads the cache base[t] = (address of its k_buf, of its scales, of its first
    position or 0) names, int64 [T, 3] on the device; k_buf / ks = one of the caches. sel: (top_p, valid_p, kpool, select_tail), a selection per row.
    rows_each: the rows each cache has in the launch: the key splits, so every row's rounding, are those of a launch over its cache alone."""
    T, H, D = q.shape
    ksp, sks = _ks(ks)
    args = (_KIND[q.dtype], da, D - da, H, T)
    tail = (float(scale) * math.log2(math.e),)
    if sel is None:
        sp = max(1, min(SPLITS, (int(window) + 63) // 64)) if window > 0 else SPLITS
        minch = 16 if window > 0 else MIN_CHUNK
        return _run(q, lambda pm, pl, pa: launch(
            _lib().mla_dec_rows_launch, q, k_buf, base, pos, pm, pl, pa, *args, sp, q.stride(0), q.stride(1), k_buf.stride(0), *tail, minch,
            int(window), ksp, sks), sinks, da, sp)
    top_p, valid_p, kpool, select_tail = sel
    if not _selection_ok(q, top_p, valid_p, kpool):
        return None
    ntop = int(top_p.shape[1])
    rows = 1 if rows_each <= ROW_EXACT_MAX_T else rows_each
    sp, minch = _fit_splits(ntop, kpool, _sparse_splits(rows, H, da), SPARSE_MIN_CHUNK)
    return _run(q, lambda pm, pl, pa: launch(
        _lib().mla_sparse_dec_rows_launch, q, k_buf, base, pos, top_p if ntop else pos, valid_p if ntop else pos, top_p.stride(0), ntop,
        kpool.bit_length() - 1, int(bool(select_tail)), pm, pl, pa, *args, sp, q.stride(0), q.stride(1), k_buf.stride(0), *tail, minch, 0,
        ksp, sks), sinks, da, sp)
