# SPDX-License-Identifier: MIT
"""Launches of the native TurboQuant kernels (ext/csrc/kv/tq_attn.cu, one source for CUDA and HIP): split-K decode / verify attention and the fused K + V
row write. Device positions and lengths, no host sync, no H2D copy: capturable in a CUDA graph. Format: kv/tq_format.py; splits: kv/packed_plan."""
from __future__ import annotations

import functools
from types import SimpleNamespace

import torch

from kyojin_core.backends import caps
from kyojin_core.engine.tq_store import fmt_table
from kyojin_core.kv import packed_plan as PP
from kyojin_core.kv import paged as PG
from kyojin_core.kv import tq_format as F
from kyojin_core.kv import tq_torch as TT

CH = 64                                               # fp16 keys (sink + window) per slice


@functools.cache
def ext():
    """the native ext when it has the TurboQuant kernels, else None"""
    try:
        from kyojin_core.ext import has_native_ext, load_ext
        m = load_ext() if has_native_ext() else None
    except Exception:                                 # noqa: BLE001 (no ext: the score path every cache shares)
        return None
    return m if hasattr(m, "tq_attn") and hasattr(m, "tq_write") else None


def widths_ok(D: int, kbits: int, vbits: int) -> bool:
    """the built kernels take these code widths; K and V of different widths need an ext built with TQ_MIXED_BITS, 2 / 3 bits one with TQ_MIN_BITS"""
    return ext() is not None and PP.tq_kernel_widths(D, kbits, vbits, getattr(ext(), "TQ_MIXED_BITS", False), getattr(ext(), "TQ_MIN_BITS", 4))


def attn_ok(q, kpool, rk, *, window: int, kbits: int, vbits: int) -> bool:
    return (caps.on_accel(q) and caps.on_accel(kpool[0]) and widths_ok(q.shape[-1], kbits, vbits)
            and PP.tq_shape_ok(q.shape, kpool[0].shape[1], window, kbits, vbits, rk is not None))


def _cb16(D, bits, dev):
    return fmt_table("torch", "codebook", D, bits, dtype="float16", device=dev)


@functools.lru_cache(maxsize=None)
def _cbs(D, kbits, vbits, dev):
    """the codebook pointers qdec._Kernel.launch takes (fp16)"""
    return SimpleNamespace(cbk16=_cb16(D, kbits, dev), cbv16=_cb16(D, vbits, dev))


def _qdec_cfg(*shape):
    """qdec.tq_cfg (the tensor-core pool pass), None on a build without it"""
    try:
        from kyojin_core.ext.attn_fn import qdec as QC
    except ImportError:
        return None
    return QC.tq_cfg(*shape)


def _qdec_kernel(cfg):
    from kyojin_core.ext.attn_fn import qdec as QC
    return QC.get_kernel(cfg)


def _rel_bias(bias, window: int):
    """(tab [T, Hq, ext] fp32 or None, sink logits [T, Hq] fp32 or None, ext or 0): rel-bias + sink logit; the window must cover ext"""
    if bias is None:
        return None, None, 0
    tab, snk, n = bias
    assert tab is None or window >= n, "TQ rel-bias: the fp16 ring window must cover the bias extent"
    return (None if tab is None else tab.float().contiguous()), (None if snk is None else snk.float().contiguous()), (0 if tab is None else int(n))


def attend(q, kpool, vpool, sink, ring, lens, *, scale, window, sink_n, kbits, vbits, bias=None, out=None):
    """Decode / verify at a DEVICE length: lens int32 [1] = tokens incl. the T rows; q [B, Hq, T, D] any dtype, d contiguous; sink = (sk, sv)
    [B, Hk, >= min(sink_n, L), D]; ring = (rk, rv) CIRCULAR [B, Hk, NRM, D] (slot p % NRM holds position p) or None without a window; out (optional) any
    strides. The pool keys [S, T0) run on tensor cores (ext/attn_fn/cu/qdec.cu, TQHM) when that kernel builds, else on the pool pass of tq_attn.cu;
    the fp16 keys (+ rel-bias / sink logit, verify rows reading the pool) and the q rotation in tq_attn; one merge + un-rotation launch."""
    B, Hq, T, D = q.shape
    Hk, cap = kpool[0].shape[1], kpool[0].shape[2]
    RT = (Hq // Hk) * T
    dev, m = q.device, ext()
    qc = _qdec_cfg(D, Hq, Hk, T, kbits, vbits, float(scale), int(sink_n), int(window)) if B == 1 and cap % 16 == 0 else None
    kern = None if qc is None else _qdec_kernel(qc)
    nrb, rows_x = PP.cdiv(RT, 8), PP.cdiv(RT, 8 if kern is None else qc["rb"])
    nspl = PP.ext_splits(cap, B * Hk * rows_x, caps.units(dev), *(() if kern is None else (kern.blocks_per_sm(),)))
    nfs = PP.fp16_slices(cap, T, sink_n, window, CH)
    P = nspl + nfs
    so, ml = PG.partials(B * Hk * RT * P, D, q)
    rk, rv = ring if ring is not None and ring[0] is not None and ring[0].shape[2] > 0 else sink          # no ring: never-read stand-ins
    tab, snk, n_bias = _rel_bias(bias, window)
    out = torch.empty(B, Hq, T, D, dtype=q.dtype, device=dev) if out is None else out
    q = q if q.stride(-1) == 1 else q.contiguous()
    kw, vw = TT._i32(kpool[0]), TT._i32(vpool[0])
    sg = fmt_table("torch", "signs", D, device=dev)
    qr = None if kern is None else torch.empty(B, T, Hq, D, dtype=torch.float16, device=dev)
    m.tq_attn(q, kw, kpool[1], vw, vpool[1], *sink, rk, rv, TT._cb(D, kbits, dev), TT._cb(D, vbits, dev), sg, lens, tab, snk, so, ml, out,
              float(scale), int(sink_n), int(window), int(kbits), int(vbits), nspl, nfs, CH, n_bias, nrb, 0 if kern is None else nspl, qr)
    if kern is not None:
        lens = lens.to(torch.int32)
        ptrs = [qr.data_ptr(), kw.data_ptr(), vw.data_ptr(), lens.data_ptr(), lens.data_ptr(), 0, so.data_ptr(), ml.data_ptr(),
                kpool[1].data_ptr(), vpool[1].data_ptr(), 0]
        kern.launch((B * Hk * rows_x, nspl), ptrs, [P, cap // 16, nspl], _cbs(D, kbits, vbits, dev))
        m.tq_merge(so, ml, sg, out, Hk, P)
    return out


def write(state: dict, k_new, v_new, p, n_kv: int, D: int) -> None:
    """RAW k / v rows ([T, n_kv * D], post-rope) at the device positions p (long [T]): rotation (fast Walsh-Hadamard transform), quantize, pack and the pool /
    sink / ring stores of K and V in one launch. Same format as tq_torch.tq_write (a code may differ where y / |y| sits on a midpoint within an fp32 ulp
    of the summation order of the rotation)."""
    kb, vb, sink, _, nrm = state["_tqfmt"]
    dev = p.device
    rows = [x if x.stride(-1) == 1 else x.contiguous() for x in (y.reshape(p.numel(), -1) for y in (k_new, v_new))]
    tables = [f(D, b, dev) for b in (kb, vb) for f in (TT._cb, TT._mid)]
    ring = ("rk", "rv") if nrm else ("sk", "sv")
    ext().tq_write(*rows, p.reshape(-1).to(torch.long), fmt_table("torch", "signs", D, device=dev), *tables,
                   *(state["tq_" + n][0] for n in ("kw", "ks", "vw", "vs", "sk", "sv", *ring)), n_kv, D, kb, vb, int(sink), int(nrm))
