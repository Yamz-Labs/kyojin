# SPDX-License-Identifier: MIT
"""Weights read as stored (NVFP4 / MXFP4 / FP8 safetensors, GGUF K / IQ / Q8_0), host side: which of them stay stored (the load flags), the row
concatenation of linears a model fused on one input, the Pack of a quantised safetensors linear, the loader's thread pool. No array library."""
from __future__ import annotations

import os

import numpy as np

from kyojin_core.ext.mlx import flags as _flags, foreign_gguf as GF, foreign_pack as FP
from kyojin_core.weights import loadcache as LC
from kyojin_core.weights.fp8_pack import _FP8B_CACHE, _fp8b_pack, fp8_pack  # noqa: F401  (names of the loaders and their tests)
from kyojin_core.weights.formats import DENSE_FMT, FP8B_FMT, MXFP4_FMT, NVFP4_FMT, Q8_0_FMT


def fp8stored() -> bool:
    """Flag fp8stored (KYOJIN_FP8STORED, default 1, read at load): FP8 E4M3 safetensors linears and GGUF Q8_0 tensors stay one byte per weight on the device and are
    read as stored (GEMV for few rows, simdgroup-matrix kernel for 9..56, decode + matmul above). 2 = the same plus a resident fp16 copy that runs the matmul from 16 rows.
    0 = decoded to fp16 at load, as before."""
    return _flags.value("fp8stored") not in ("0", "")


def fp8_f16copy() -> bool:
    return _flags.value("fp8stored") == "2"


def kstored() -> bool:
    """Flag kstored (KYOJIN_KSTORED, default 1, read at load): GGUF Q5_K / Q6_K / IQ4_XS matrices stay as stored on the device (GEMV for few rows). 2 = the same plus a
    resident fp16 copy for the rows above (kept only while it fits, _f16copy_fits). 0 = decoded to fp16 at load, as before."""
    return _flags.value("kstored") not in ("0", "")


def k_f16copy() -> bool:
    return _flags.value("kstored") == "2"


_GGUF_FMTS = tuple(FP.FORMATSK) + tuple(f for f in FP.FORMATS if f != NVFP4_FMT) + (Q8_0_FMT,)      # the formats a GGUF reader produces (nvfp4 is the converted packs' own, merged above)
_FP4_GROUP = {NVFP4_FMT: 16, MXFP4_FMT: 32}      # block-scaled 4-bit formats read in place -> weights per scale


_STORED_CONCAT_FMTS = frozenset(tuple(FP.FORMATSK) + (Q8_0_FMT, NVFP4_FMT))     # formats whose Pack arrays concatenate row-wise as stored
_ONE_GSCALE_FMTS = frozenset((NVFP4_FMT,))     # ... and that must share one global scale across the merged members
_PARTIALK_FMTS = frozenset(tuple(FP.FORMATSK) + ("iq4_nl",))     # K-class formats with a partial-chunk kernel


class Split:
    """The members of a sanitize-fused linear whose GGUF types differ, each kept as its stored Pack (no decoded copy); served by SplitLinear."""
    fmt = "split"

    def __init__(self, packs):
        self.packs = list(packs)
        self.n, self.k = sum(p.n for p in self.packs), self.packs[0].k


def _concat_rows_exact(packs):
    """Same-input linears that sanitize concatenated along the output rows, as one Pack. fp8b members (one byte per weight, fp16 block scales with a
    power-of-two per-tensor gscale) get one common gscale: each member's meta is rescaled by a power of two, which fp16 holds exactly (checked)."""
    p0 = packs[0]
    if len(packs) == 1:
        return p0
    same = all(p.fmt == p0.fmt and p.k == p0.k and np.ndim(p.gscale) == 0 for p in packs) and len({float(p.gscale) for p in packs}) == 1
    if p0.fmt in _STORED_CONCAT_FMTS and (same or p0.fmt in _ONE_GSCALE_FMTS and all(p.fmt == p0.fmt and p.k == p0.k for p in packs)):      # blocks read as stored (GGUF K / IQ / Q8_0, converted NVFP4): every array is row-major per output row, so rows concatenate as stored bytes (exact)
        if not same:
            raise ValueError(f"sanitize concatenated {p0.fmt} linears with different global scales {[float(p.gscale) for p in packs]}: re-run tools/glm_dense4_convert.py (one global scale per fused group)")
        ex = {}
        for key in p0.extra:
            vs = [p.extra.get(key) for p in packs]
            if all(isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == p.n for v, p in zip(vs, packs)):
                ex[key] = np.concatenate([np.ascontiguousarray(v) for v in vs], 0)
            elif all(isinstance(v, np.ndarray) and isinstance(vs[0], np.ndarray) and np.array_equal(v, vs[0]) for v in vs) or all(not isinstance(v, np.ndarray) and v == vs[0] for v in vs):
                ex[key] = vs[0]
            else:
                raise ValueError(f"sanitize concatenated {p0.fmt} linears whose extra {key!r} is not per-row: not merged")
        return FP.Pack(p0.fmt, sum(p.n for p in packs), p0.k, np.concatenate([np.ascontiguousarray(p.qs) for p in packs], 0),
                       None if p0.meta is None else np.concatenate([np.ascontiguousarray(p.meta) for p in packs], 0), p0.gscale, ex)
    if any(p.fmt in _GGUF_FMTS for p in packs):                  # GGUF members of different types (GLM-5.3 MLA qkv_a: attn_q_a Q6_K + attn_kv_a_mqa Q8_0): each member stays stored, outputs concatenated (SplitLinear)
        bad = [(p.fmt, p.k, np.ndim(p.qs)) for p in packs if p.k != p0.k or np.ndim(p.qs) != 2 or not (p.fmt in _GGUF_FMTS or p.fmt == DENSE_FMT)]
        if bad:
            raise ValueError(f"sanitize concatenated GGUF linears of formats {[p.fmt for p in packs]} that cannot be split into stored members: {bad}")
        return Split(packs)
    if any(p.fmt != FP8B_FMT or p.k != p0.k for p in packs):
        raise ValueError(f"sanitize concatenated linears of formats {[p.fmt for p in packs]}: only fp8b members (or NVFP4 with one global scale) are merged as stored")
    gs = max(float(p.gscale) for p in packs)
    metas = []
    for p in packs:
        m = (p.meta.astype(np.float32) * np.float32(float(p.gscale) / gs)).astype(np.float16)
        assert np.array_equal(m.astype(np.float32) * np.float32(gs), p.meta.astype(np.float32) * np.float32(p.gscale)), "fp8b rescale not exact"
        metas.append(m)
    return FP.Pack(FP8B_FMT, sum(p.n for p in packs), p0.k, np.concatenate([np.ascontiguousarray(p.qs) for p in packs], 0),
                   np.concatenate(metas, 0), np.float32(gs))


def st_linear_pack(ck, c, block, p):
    """The Pack a quantised safetensors linear is served as (load_foreign, and the V2 generic MLX binder weights/pack_bind.py: one code path).
    ck: Checkpoint-like (raw / scale_f32 / f32 / info / config), c: vendor_input.classify_linear(ck.info(), p), block: VI._config_block(ck.config).
    FP8 E4M3 stays stored (scale per row, or block-scaled fp8b) under flag fp8stored; E5M2 and odd blocks are decoded to fp16; NVFP4 / MXFP4 stay stored."""
    from kyojin_core.weights import vendor_input as VI
    tag8 = ck.raw(c["weight"])[0] if c["fmt"].startswith("fp8_") else None
    if fp8stored() and tag8 == "F8_E4M3" and (pk := fp8_pack(ck, c, block)) is not None:      # flag fp8stored: E4M3 bytes as stored
        return pk
    if c["fmt"].startswith("fp8_"):                                # E5M2, blocks that straddle the 32-weight units: fp16 at load
        w = np.asarray(VI.load_linear(ck, p, block)).astype(np.float16)
        return FP.Pack(DENSE_FMT, w.shape[0], w.shape[1], w)
    if c["fmt"] in _FP4_GROUP:
        return FP.pack_from_safetensors(ck, c)
    raise ValueError(f"{p}: {c['fmt']} ({c['detail']}) is not served as stored (only NVFP4 / MXFP4 / FP8); convert it first")


def stored_rows_ok(tname: str, k: int) -> bool:
    """a [*, k] matrix of GGUF type `tname` stays in its stored blocks: a type with a Metal kernel (Q8_0 behind fp8stored, K / IQ behind kstored)
    and k a multiple of the type's kernel alignment"""
    ok = tname in GF.KERNEL_TYPES or (tname in GF.KERNEL_TYPES8 and fp8stored()) or (tname in GF.KERNEL_TYPESK and kstored())
    return bool(ok) and k % GF.stored_k_align(tname) == 0


_POOL: list = []


def load_threads() -> int:
    """Worker threads of the loader (KYOJIN_LOAD_THREADS, default min(16, cores); 1 = serial). The expert tensors are mmap views: one thread faults them in at ~1 GiB/s,
    a few threads reach the SSD's 3-6 GiB/s, and the CSF scale decode / the stacking copies release the GIL."""
    v = os.environ.get("KYOJIN_LOAD_THREADS")
    return max(1, int(v)) if v else min(16, os.cpu_count() or 4)


def pmap(fn, items):
    """[fn(x) for x in items], in order, on the loader's thread pool (serial when load_threads() == 1 or there is one item)."""
    items = list(items)
    n = load_threads()
    if n <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    if not _POOL or _POOL[0]._max_workers != n:
        from concurrent.futures import ThreadPoolExecutor
        _POOL[:] = [ThreadPoolExecutor(n, thread_name_prefix="kyojin-load")]
    return list(_POOL[0].map(fn, items))


def _stack_par(arrs):
    """np.stack(arrs) with the copies spread over the loader's threads (the sources are mmap views: this is also where the pages are read)."""
    out = np.empty((len(arrs),) + arrs[0].shape, arrs[0].dtype)
    pmap(lambda i: LC.copy_into(out[i], arrs[i]), range(len(arrs)))
    return out
