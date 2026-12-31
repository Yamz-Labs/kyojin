# SPDX-License-Identifier: MIT
"""Dense-block dispatch of the GPU device backends, once: which rows of a linear / head / router / add / norm take which launch, the fused add + norm
memo and the derived-weight caches. `be.xp` = the array library, `be.K` / `be.kern(name)` = the backend's kernels; `fastops()` = the shared Triton ops."""
from __future__ import annotations

import os
import weakref
from dataclasses import replace

from kyojin_core.backends import caps
from kyojin_core.graph import block_exp as BX
from kyojin_core.graph import head_screen as HS
from kyojin_core.graph import weight_cache as WC
from kyojin_core.graph.logits_op import HeadCall, HeadOp, RouteOp
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import cast_weight, f16_pair_ok, norm_weight, raw_bytes, w16_exact
from kyojin_core.spec.state_iface import in_verify
from kyojin_core.weights.formats import Q8_0_FMT


def fastops():
    """the shared Triton ops module, or None where Triton is not installed"""
    try:
        from kyojin_core.backends import fastops_triton
    except ImportError:
        return None
    return fastops_triton


def _half_or_single(xp, t) -> bool:
    return t.dtype in (xp.bfloat16, xp.float16, xp.float32)


def _rows(x) -> int:
    return x.numel() // x.shape[-1] if x.shape[-1] else 0


def gemv_rows(be, rows: int, w) -> bool:
    """a dense linear / router over `rows` rows runs as the Triton GEMV (fastops_triton.dense_gemv_ok: 1..8 rows, more on a small weight), else the GEMM"""
    if 1 <= rows <= 8:
        return True
    if not (be.xp.is_tensor(w) and w.dim() == 2):
        return False
    ok = getattr(fastops(), "dense_gemv_ok", None)
    return bool(ok and ok(rows, int(w.shape[0]), int(w.shape[1])))


# ---------------------------------------------------------------- linear: the launches of a dense weight, else by stored format, else the op behind
def _bf16_exact(be, w):
    """the weight as bf16 when that keeps every value (once per weight), else None: the segmented projection and head kernels read bf16"""
    return w16_exact(be.__dict__.setdefault("_w16", {}), w, be.xp.bfloat16)


def _segmented_width(be, K: int) -> bool:
    """one width, one kernel: the segmented projection serves a width only where it takes every decode row count (1..8) in one launch, so that a
    row's bits never depend on how many rows share its call"""
    return be.K.segmented(K, 8) is not None


def _w12_limits(be) -> tuple:
    """the card's (most rows, least bytes) of the dense copies; off there: its opt-in limits once KYOJIN_DENSE_BITS asks for 8 or 12 bits"""
    on = be.DEVICE.block_exp
    if on[0] or os.environ.get("KYOJIN_DENSE_BITS") not in ("8", "12"):
        return on
    return getattr(be.DEVICE, "block_exp_opt", on)


def _w12(be, x, w, xround=None):
    """the 8.25- or 12.25-bit planes of a large matrix of bf16 values (graph/block_exp) for the decode rows of x, else None"""
    limits = _w12_limits(be)
    if not limits[0]:
        return None
    rows, most, bits = _rows(x), limits[0], BX.bits(w, xround or x.dtype)
    if bits == 16 or not (w.device == x.device and _half_or_single(be.xp, x) and _half_or_single(be.xp, w) and w.shape[1] > 512 and BX.takes(min(rows, 8), limits, w)
            and (rows <= most or (most == 8 and gemv_rows(be, rows, w))) and fastops() is not None):
        return None
    from kyojin_core.backends import block_exp_triton as B
    # a refusal depends on the free memory of the moment: only the decode rows settle it, never a longer prompt tail
    return WC.derived(be.__dict__.setdefault("_w12", {}), w, ("block_exp", bits), lambda: B.pack(w, bits), eager=True, keep_none=rows <= most)


def _w12_rows(be, x, planes, xround, out_dtype, through=True):
    from kyojin_core.backends import block_exp_triton as B
    n = B.rows_a_launch(planes)
    ys = [B.gemv(x[i:i + n], planes, xround, out_dtype, through) for i in range(0, x.shape[0], n)]
    return ys[0] if len(ys) == 1 else be.xp.cat(ys, 0)


PROMPT_ROWS = 32          # a longer slice outside a verify pass is a prompt's: it keeps the 16-bit weights


def _w12_wide(be, x, w, xround=None):
    """the decode rows' 8.25-bit planes (the same cache, no other copy) for the rows of a batched step that one launch serves (DeviceTable.block_exp_wide), else
    None. Its own range: `block_exp` is the rows of a decode launch, and past it `_w12_rows` would read the codes once per slice"""
    lo, hi = be.DEVICE.block_exp_wide
    limits = _w12_limits(be)
    if not (lo and limits[0] and lo <= _rows(x) <= (hi if in_verify() else min(hi, PROMPT_ROWS)) and BX.bits(w, xround or x.dtype) == 8 and w.device == x.device and _half_or_single(be.xp, x)
            and _half_or_single(be.xp, w) and w.shape[1] > 512 and BX.takes(min(_rows(x), limits[0]), limits, w) and fastops() is not None):
        return None
    from kyojin_core.backends.wdtype_mm import b8_ready
    if not b8_ready():
        return None
    from kyojin_core.backends import block_exp_triton as B
    return WC.derived(be.__dict__.setdefault("_w12", {}), w, ("block_exp", 8), lambda: B.pack(w, 8), eager=True, keep_none=False)    # as in _w12


def _live_rows(x, planes, fp32: bool) -> bool:
    """planes by input, rows one decode launch takes under an fp32 stream (fp32): it skips the zeros and sums in fp32, where the matrix instruction multiplies an fp32 x
    in three pieces. gfx1151, 3072 outputs, us, wdtype_mm.b8_rows -> this with all of the inputs live: K 8192 at 16 / 20 rows 295 / 293 -> 145 / 169,
    K 16384 580 / 580 -> 290 / 338.
    A 16-bit stream is one piece there and stays on it: 108 -> 133 | 40 and 318 -> 399 | 117"""
    from kyojin_core.backends import block_exp_triton as B
    return fp32 and len(planes) == 4 and _rows(x) <= B.rows_a_launch(planes)


def _block_exp(be, x, w, bias, xround, out_dtype):
    """rows by a large matrix of bf16 values: its copy of fewer bits. A batched step in block_exp_wide reads it once in one launch (stored by input: _live_rows);
    other rows in launches of rows_a_launch, 8 by output (in either range a row's bits do not depend on the row count)"""
    if bias is not None or x.dim() != 2:
        return None
    wide = _w12_wide(be, x, w, xround)
    planes = _w12(be, x, w, xround) if wide is None else wide
    if planes is None:
        return None
    fp32 = "fused_proj" in be.DEVICE.linear_steps and _segmented_width(be, w.shape[1])      # the segmented projection's contract: the fp32 sums, rounded once
    out, through = out_dtype or (be.xp.float32 if fp32 else None), not fp32
    if wide is not None and not _live_rows(x, planes, (xround or x.dtype) == be.xp.float32):
        from kyojin_core.backends.wdtype_mm import b8_rows
        y = b8_rows(x, planes, xround, out, through)
        if y is not None:
            return y
    return _w12_rows(be, x, planes, xround, out, through)


def _fused_proj(be, x, w, bias, xround, out_dtype):
    """decode rows: the segmented projection launch (reads the weight as bf16, rounds x in its stage); a batched decode step (9 to 16 rows on the
    dense GEMV's range) is one launch of two halves, two launches of 8 and the rest for an odd count"""
    if bias is not None or x.dim() != 2 or not ((_rows(x) <= 8 or (_rows(x) <= 16 and gemv_rows(be, _rows(x), w))) and _segmented_width(be, w.shape[1])):
        return None
    w = _bf16_exact(be, w)
    if w is None:
        return None
    folds = xround is not None and (x.dtype, xround) in be._xround_pairs()
    x = x if folds else _to(x, xround)
    out = be.xp.float16 if out_dtype == be.xp.float16 else be.xp.float32         # the sum rounded in the store: the bits of the cast behind it
    n = x.shape[0] if x.shape[0] % 2 == 0 else 8
    ys = [be.K.linear_bf16_multi(x[i:i + n], [w], be._lin, xround=xround if folds else None, out=out)[0] for i in range(0, x.shape[0], n)]
    return ys[0] if len(ys) == 1 else be.xp.cat(ys, 0)


def _dense_gemv(be, x, w, bias, xround, out_dtype):
    """few rows: the dense GEMV; fp32 x rounded to 16 bits on load (same bits as the cast, one launch less)"""
    xp, ft = be.xp, fastops()
    if ft is None or not (gemv_rows(be, _rows(x), w) and w.shape[1] >= 64 and w.device == x.device and _half_or_single(xp, x) and _half_or_single(xp, w)):
        return None
    # every row count takes dense_gemv (the gemv_triton one-row kernel differs from it by a few ulps and flipped argmaxes in the spec arm)
    folds = xround in (xp.bfloat16, xp.float16) and x.dtype == xp.float32 and bias is None
    return ft.dense_gemv(x if folds else _to(x, xround), w, bias=bias, out_dtype=out_dtype or xround or x.dtype, xround=xround if folds else None)


def few_rows(x, w, out_dtype=None):
    """decode rows x [.., K] on a dense device weight w [N, K] for a backend that rounds its products to the weight's dtype: the wide product
    for a batched step on a bf16 weight (WIDE_ROWS), the dense GEMV up to the row count it beats the build's vendor GEMM at (caps.dense_gemv_rows), the weight read as stored; None = the caller's GEMM. out_dtype: a wider
    result (head)"""
    if not (caps.on_accel(x) and w.dim() == 2 and w.device == x.device and w.shape[1] >= 64):
        return None
    if out_dtype is None and str(w.dtype).endswith("bfloat16") and WIDE_ROWS[0] <= _rows(x) <= WIDE_ROWS[1]:
        from kyojin_core.backends.wdtype_mm import wide_rows_mm          # gfx1151, us, GEMM -> this at 9 to 64 rows: [3584, 1024] 63 -> 42, [1024, 3584] 113 -> 49
        y = wide_rows_mm(x, w, w.dtype, w.dtype)
        if y is not None:
            return y
    if not 1 <= _rows(x) <= caps.build().dense_gemv_rows:
        return None
    ft = fastops()
    if ft is None:
        return None
    return ft.dense_gemv(x, w, out_dtype=out_dtype or w.dtype, xround=None if out_dtype else w.dtype)


def _small_gemv(be, x, w, bias, xround, out_dtype):
    """a tiny / narrow 16-bit weight under fp32 decode rows, or a tiny one under the 16-bit stream: one launch with the roundings of cast, product, cast"""
    from kyojin_core.backends.torch_ref import near16
    gs, x = be.kern("glue_small"), _to(x, xround)
    w = near16(x, w)
    if not gs.small_linear_ok(x, w) or (bias is not None and x.dtype != be.xp.float32):
        return None
    y = gs.small_linear(x, w)
    return y if bias is None else y + bias


WIDE_ROWS = (9, 64)       # rows of a batched step served by the matrix-unit product that reads the stored weight once (gfx1151 against the vendor GEMM)


def _wide_mm(be, x, w, bias, xround, out_dtype):
    """the rows of a batched step: one launch reads the 16-bit weight in place once for all of them, with the roundings of the GEMM behind linear()
    (bf16 weight: x and the result in bf16, both in fp16 for a small weight that fp16 holds exactly; fp16 weight under fp16 rows: both in fp16)"""
    xp = be.xp
    half = w.dtype == xp.float16
    if not (half or (w.dtype == xp.bfloat16 and _rows(x) <= WIDE_ROWS[1])) or _rows(x) < WIDE_ROWS[0] or not _half_or_single(xp, x):
        return None
    x = _to(x, xround)
    from kyojin_core.backends.wdtype_mm import wide_f16_ok, wide_rows_mm
    if half and (x.dtype != xp.float16 or not wide_f16_ok(_rows(x), *w.shape, w.stride(0))):
        return None
    small = half or x.dtype == xp.float16 and w.numel() <= 1 << 22 and w16_exact(be.__dict__.setdefault("_w16", {}), w, xp.float16) is not None
    y = wide_rows_mm(x, w, xp.float16 if small else xp.bfloat16, x.dtype)
    return y if y is None or bias is None else y + bias


LINEAR_STEPS = {"block_exp": _block_exp, "fused_proj": _fused_proj, "dense_gemv": _dense_gemv, "wide_mm": _wide_mm, "small_gemv": _small_gemv}      # DeviceTable.linear_steps names them in order


def _to(x, dtype):
    return x if dtype is None or x.dtype == dtype else x.to(dtype)


def device_linear(be, x, *, weight, bias=None, xround=None, out_dtype=None):
    """linear() with x rounded to xround and the result to out_dtype. A dense weight on the device: the launches of the table; then by stored format:
    foreign quant (fq_gemv) | EXL3 (trellis) | the op behind"""
    xround = None if x.dtype == xround else xround
    if caps.on_accel(x) and be.xp.is_tensor(weight) and weight.dim() == 2:
        for step in be.DEVICE.linear_steps:
            y = LINEAR_STEPS[step](be, x, weight, bias, xround, out_dtype)
            if y is not None:
                return _to(y, out_dtype)
    from kyojin_core.backends.foreign_quant_kernels import ForeignQuantMixin, can_handle_dense
    from kyojin_core.backends.exl3_kernels import Exl3Mixin, _is_exl3
    x = _to(x, xround)
    if can_handle_dense(x, weight):
        y = ForeignQuantMixin.linear(be, x, weight=weight, bias=bias)
    elif _is_exl3(weight):
        y = Exl3Mixin.linear(be, x, weight=weight, bias=bias)
    else:
        y = be._ref_call("linear", x, weight=weight, bias=bias)
    return _to(y, out_dtype)


def linear_multi(be, x, weights):
    """the decode rows of x through several dense weights in one fused projection launch (same values as linear() per weight, to fp32 rounding when an 8-bit copy joins the fused launch); None = not eligible"""
    if not ("fused_proj" in be.DEVICE.linear_steps and caps.on_accel(x) and x.dim() == 2 and 1 <= len(weights) <= be.K._kern("fused_proj").MAXSEG
            and x.shape[0] <= 16 and _segmented_width(be, x.shape[1])):
        return None
    if not all(be.xp.is_tensor(w) and w.dim() == 2 and w.shape[1] == x.shape[1] and w.device == x.device for w in weights):
        return None
    if x.shape[0] > 8:
        return _multi_batched(be, x, weights)
    ws = [_bf16_exact(be, w) for w in weights]
    if any(w is None for w in ws):
        return None
    planes = [_w12(be, x, w) if "block_exp" in be.DEVICE.linear_steps else None for w in ws]
    ap = be.K._kern("fused_proj")
    can_b8 = hasattr(ap, "F_B8") and hasattr(ap, "f_b8_planes") and x.dtype in (be.xp.float16, be.xp.bfloat16)
    fusable = [p is None or (can_b8 and ap.f_b8_planes(p)) for p in planes]
    if not any(p is not None and f for p, f in zip(planes, fusable)):
        rest = [w for w, p in zip(ws, planes) if p is None]
        ys = be.K.linear_bf16_multi(x, rest, be._lin) if rest else []
        if ys is None:
            return None
        ys = iter(ys)
        return [next(ys) if p is None else _w12_rows(be, x, p, None, be.xp.float32) for p in planes]
    T, K = int(x.shape[0]), int(x.shape[1])
    run = be.K.segmented(K, T)
    if run is None:
        return None
    segs = []
    for w, p, f in zip(ws, planes, fusable):
        if not f:
            continue
        if p is None:
            seg = ap.Seg(w.contiguous(), None, int(w.shape[0]), K, 0, ap.F_BF, 1.0, "lin")
        else:
            seg = ap.Seg(p[0], p[1], int(w.shape[0]), K, 0, ap.F_B8, 1.0, "lin", base=p[2])
        seg.out = be.xp.empty((T, seg.rows), dtype=be.xp.float32, device=x.device)
        segs.append(seg)
    run.run(segs, [x.contiguous(), None, None], T)
    ys = iter(s.out for s in segs)
    return [next(ys) if f else _w12_rows(be, x, p, None, be.xp.float32) for p, f in zip(planes, fusable)]


def _multi_batched(be, x, weights):
    """linear_multi for the 9 to 16 rows of a batched step: the weights the segmented projection reads as bf16 share one launch, the others (their copy of fewer
    bits) each take linear()'s. None = fewer than two to join, or an odd row count"""
    T = int(x.shape[0])
    if T % 2 or "fused_proj" not in be.DEVICE.linear_steps:
        return None
    joined = {i: _bf16_exact(be, w) for i, w in enumerate(weights)
              if gemv_rows(be, T, w) and _w12_wide(be, x, w) is None and _w12(be, x, w) is None}
    joined = {i: w for i, w in joined.items() if w is not None}
    if len(joined) < 2:
        return None
    ys = be.K.linear_bf16_multi(x, list(joined.values()), be._lin)
    if ys is None:
        return None
    ys = dict(zip(joined, ys))
    return [ys[i] if i in ys else device_linear(be, x, weight=w) for i, w in enumerate(weights)]


# ---------------------------------------------------------------- output head
SCREEN_SPARE = 1 << 30       # free bytes left beside the 4-bit head copy: its encoder's chunks, then the states of the requests


class ScreenedHead(HeadOp):
    """the two-stage head (graph/head_screen) of the torch cards: a Q4_K copy and the extension's rescore kernel"""
    OPS = "torch"

    @property
    def xp(self):
        return get_ops(self.OPS).xp

    def screen_copy(self, c):
        """(4-bit Q4_K copy, err) of a dense 16-bit head on the device; None inside a capture that finds no copy yet (the warm-up run makes it)"""
        from kyojin_core.backends import foreign_quant_kernels as FQ
        xp, w = self.xp, self.screen_weight(c)
        if not (xp.is_tensor(w) and caps.on_accel(w) and w.device == c.x.device and HS.eligible(replace(c, weight=w), (xp.bfloat16, xp.float16))
                and hasattr(FQ._get_ext(), "portable_head_rescore")):
            return None

        def make():
            from kyojin_core.weights.q4k_encode import encode_rows
            K = int(w.shape[1])
            if caps.alloc_free_bytes(w.device) < c.vocab * K * 9 // 16 + SCREEN_SPARE:
                return None                                   # a full card keeps the full head: decided once per weight
            packed, en, wn = encode_rows(xp, w[:c.vocab])
            return FQ.adopt_rows(self.be, "q4_k", packed, K), HS.row_err(get_ops("torch"), en, wn, K)
        return WC.derived(self.be.__dict__.setdefault("_head_screen", {}), w, ("screen", c.vocab), make, eager=True)

    def screen_product(self, x, handle):
        from kyojin_core.backends.foreign_quant_kernels import ForeignQuantMixin
        return ForeignQuantMixin.linear(self.be, x.float() if x.dtype == self.xp.bfloat16 else x, weight=handle)      # fp16 or fp32 logits: HS.REL holds

    def rescore(self, *a):
        from kyojin_core.ext.portable_glue import head_rescore
        return head_rescore(*a)


class DeviceHead(ScreenedHead):
    """EXL3 | decode rows on the head decode kernel (raw Q8_0 or a cached bf16 copy) | foreign quant | the dense weight: GEMV, or a bf16 weight read
    in place under rows of any dtype (mixed-dtype GEMM, else widened vocab tiles). DeviceTable.head_steps names the dense launches of the device."""

    def whole(self, c):
        from kyojin_core.backends.exl3_kernels import Exl3Mixin, _is_exl3
        if _is_exl3(c.weight):
            return Exl3Mixin.lm_head(self.be, c.x, **c.kw())
        return self._decode(c) if "decode" in self.be.DEVICE.head_steps else None

    def _raw_head(self, c):
        """(bytes, fmt) of a head the decode kernel reads as stored, else None"""
        be = self.be
        b = raw_bytes(c.weight, c.x.device, be._raw, be.xp)
        if b is None and getattr(be, "raw_source", None) is not None:
            r = be._lin.get(("headraw",))
            if r is None:
                r = be._lin[("headraw",)] = be.raw_source("output.weight") or False
            b = (r.data, r.fmt) if r else None
        return b

    stored_head = None       # the FqMatrix screen_copy found: the rescore reads its rows

    def screen_copy(self, c):
        raw = self._raw_head(c) if "decode" in self.be.DEVICE.head_steps else None
        if self.stored(c):
            return None if raw is not None and raw[1] == Q8_0_FMT else self._screen_stored(c)      # raw Q8_0 keeps its decode kernel
        if raw is not None:
            return None                                       # the full head reads the stored bytes, not the dense weight
        return super().screen_copy(c)

    def _screen_stored(self, c):
        """the screen of a head kept as stored: worth it above 4.5 bits (the Q4_K copy reads K * 9 / 16 bytes a row), rescored on the stored rows"""
        from kyojin_core.backends import foreign_quant_kernels as FQ, fp4_rows as F4
        xp, x, w = self.xp, c.x, c.weight
        V, K = int(w.shape[0]), int(w.shape[1])
        if not (1 <= _rows(x) <= HS.max_rows() and V >= c.vocab >= HS.MIN_VOCAB and K == x.shape[-1] and K % HS.GROUP == 0 and F4.rescores(w.fmt, K, x.device)):
            return None
        ent = FQ._upload_dense(self.be, w, x.device)
        if not (ent.meta is None and F4.form(ent) == ent.fmt and ent.qs.numel() > V * K * 9 // 16):      # plain stored rows, more bytes than the copy's
            return None

        def make():
            from kyojin_core.weights.q4k_encode import encode_rows
            if caps.alloc_free_bytes(x.device) < c.vocab * K * 9 // 16 + SCREEN_SPARE:
                return None
            packed = xp.empty((c.vocab, K // 256 * 144), dtype=xp.uint8, device=x.device)
            en, wn = (xp.empty(c.vocab, dtype=xp.float32, device=x.device) for _ in range(2))
            for a in range(0, c.vocab, 16384):
                sub = ent.qs[a:min(a + 16384, c.vocab)].contiguous()
                b = a + len(sub)
                packed[a:b], en[a:b], wn[a:b] = encode_rows(xp, F4.decode(ent.fmt, sub, None, len(sub), K) * ent.gs)
            return FQ.adopt_rows(self.be, "q4_k", packed, K), HS.row_err(get_ops("torch"), en, wn, K)
        copy = WC.derived(self.be.__dict__.setdefault("_head_screen", {}), ent.qs, ("screen", c.vocab), make, eager=True)
        if copy is not None:
            self.stored_head = ent
        return copy

    def screen_weight(self, c):
        return c.weight if self.stored_head is None else self.stored_head.qs

    def rescore(self, s, x, w, err, lim, rel):
        if self.stored_head is None:
            return super().rescore(s, x, w, err, lim, rel)
        from kyojin_core.backends import fp4_rows as F4
        return F4.rescore(self.stored_head.fmt, s, x, w, None, self.stored_head.gs, err, lim, rel)

    def screen_rows(self, c):
        """the rows as the full head reads them: its decode kernel stages them in saturated fp16"""
        x, w, be = c.x, c.weight, self.be
        if self.stored_head is not None:                      # the rescore kernel reads fp16 or fp32
            return x.float() if x.dtype == be.xp.bfloat16 else x
        if ("decode" in be.DEVICE.head_steps and c.mult == 1.0 and x.dim() == 2 and x.dtype != be.xp.float16
                and be.K._kern("lm_head_rows").takes("bf16", int(x.shape[1]), min(int(x.shape[0]), 8))      # past its rows: what it reads for a row of a smaller pass
                and _bf16_exact(be, w) is not None):
            return x.float().clamp(-65504.0, 65504.0).half()
        return x

    def _decode(self, c):
        be, xp, x, weight = self.be, self.be.xp, c.x, c.weight
        if not (c.mult == 1.0 and caps.on_accel(x) and x.dim() == 2 and 1 <= x.shape[0] <= 8):
            return None
        b = self._raw_head(c)
        if b is not None and b[1] == Q8_0_FMT:
            return be.K.lm_head_decode(x, b[0], Q8_0_FMT, c.vocab, c.softcap)
        if xp.is_tensor(weight) and weight.dim() == 2 and weight.shape[0] >= c.vocab:
            w = _bf16_exact(be, weight)
            return None if w is None or not w.is_contiguous() else be.K.lm_head_decode(x, w, "bf16", c.vocab, c.softcap)
        return None

    def stored(self, c):
        from kyojin_core.backends.foreign_quant_kernels import can_handle_dense
        return can_handle_dense(c.x, c.weight)

    def dense(self, c):
        xp, x, weight, steps = self.be.xp, c.x, c.weight, self.be.DEVICE.head_steps
        if not (xp.is_tensor(weight) and weight.dim() == 2):
            return None
        W = weight[:c.vocab]
        if ("gemv" in steps and caps.on_accel(x) and weight.device == x.device and weight.shape[1] >= 64
                and _half_or_single(xp, weight) and _half_or_single(xp, x) and 1 <= _rows(x) <= 8 and fastops() is not None):
            return fastops().dense_gemv(x, W, out_dtype=xp.float32)
        if "wide" in steps and weight.dtype == xp.bfloat16 and caps.on_accel(x) and _half_or_single(xp, x):      # read in place: fp32 logits, no copy of the weight
            y = self.be.kern_shared("wdtype_mm").mm_wdtype(x, W)
            return xp.cat([x.float() @ W[i:i + 16384].float().T for i in range(0, W.shape[0], 16384)], -1) if y is None else y
        return None

    def reference(self, c):
        return self.be._ref_call("lm_head", c.x, **c.kw())


def draft_head_q8(be, weight, vocab, bits=8):
    """the MTP draft's vocab head, read every step: bits 4 = the Q4_K copy the trunk's screened head keeps (one copy for both), else, or where there
    is none, int8 rows + fp32 per-row scale (half the bytes of the bf16 head). Draft only: the trunk head stays bf16 and verifies every drafted
    token. None = keep bf16 (not a dense 16-bit device matrix, or no Triton)."""
    xp = be.xp
    if not (xp.is_tensor(weight) and caps.on_accel(weight) and weight.dim() == 2 and weight.shape[0] >= vocab
            and weight.dtype in (xp.bfloat16, xp.float16) and weight.shape[1] % 64 == 0):
        return None
    if bits == 4:
        copy = DeviceHead(be).screen_copy(HeadCall(x=weight[:1], vocab=vocab, softcap=0.0, weight=weight))
        if copy is not None:
            return copy[0]
    if fastops() is None:
        return None
    q = xp.empty((1, vocab, weight.shape[1]), dtype=xp.int8, device=weight.device)
    sc = xp.empty((1, vocab), dtype=xp.float32, device=weight.device)
    for r0 in range(0, vocab, 16384):                              # chunked: no full fp32 copy of the head
        w = weight[r0:min(vocab, r0 + 16384)].float()
        s = (w.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
        q[0, r0:r0 + w.shape[0]] = xp.round(w / s[:, None]).clamp_(-127, 127).to(xp.int8)
        sc[0, r0:r0 + w.shape[0]] = s
    return q, sc


def draft_head_signs(be, weight, vocab):
    """the sign copy of a dense 16-bit head for a drafter that reads the top of its rows (graph/draft_screen), one copy a head for every drafter that reads
    it, None where the op table has not measured it"""
    from kyojin_core.graph import draft_screen as DS
    xp = be.xp
    if not (get_ops("torch").DRAFT_SIGNS and xp.is_tensor(weight) and weight.dtype in (xp.bfloat16, xp.float16) and weight.is_contiguous() and DS.fits(weight)):
        return None
    from kyojin_core.ext.portable_glue import LAUNCH
    if not (LAUNCH.has("sign_scores") and LAUNCH.has("head_rescore")):
        return None
    return WC.derived(be.__dict__.setdefault("_head_screen", {}), weight, ("signs", vocab), lambda: DS.make(weight[:vocab]))


def draft_head_rows(be, qh, n: int):
    """the first n vocabulary rows of a draft_head_q8 / draft_head_signs head, read in place"""
    if hasattr(qh, "first"):
        return qh.first(n)
    if isinstance(qh, tuple):
        return tuple(t[:, :n] for t in qh)
    from kyojin_core.backends.foreign_quant_kernels import first_rows
    return first_rows(be, qh, n)


def draft_head_logits(be, x, qh):
    if hasattr(qh, "first"):
        from kyojin_core.graph import draft_screen as DS
        return DS.logits(x.reshape(-1, x.shape[-1]), qh)
    if not isinstance(qh, tuple):
        return DeviceHead(be).screen_product(x.reshape(-1, x.shape[-1]), qh)
    q, sc = qh
    zeros = be.xp.zeros(x.numel() // x.shape[-1], dtype=be.xp.long, device=x.device)
    return fastops().dense_gemv_indexed(x.reshape(-1, x.shape[-1]), q, zeros, 1, sc)


def hc_mix_rows(xp, xr, fn, fallback):
    """few-row fp32 mHC gate mix (e.g. the head's [1, hc * D] x [hc, hc * D]^T): Triton GEMV (the vendor fp32 SGEMM takes ~0.4 ms at N=4)"""
    f32 = xp.float32
    if (caps.on_accel(xr) and caps.on_accel(fn) and xr.dim() == 2 and fn.dim() == 2 and xr.dtype == f32 and fn.dtype == f32
            and 1 <= xr.shape[0] <= 8 and xr.shape[1] == fn.shape[1]):
        ft = fastops()
        if ft is not None:
            return ft.dense_gemv(xr, fn, out_dtype=f32)
    return fallback(xr, fn)


# ---------------------------------------------------------------- router
def decode_softmax(c, lg):
    """1..8 rows of softmax logits: scores, top-k and weights in the one launch every router port shares; None where it does not apply"""
    if c.multi or c.score != "softmax" or not caps.on_accel(lg):
        return None
    from kyojin_core.backends.cuda.kernels import route_softmax as rs
    return rs.route_softmax_topk(lg, c.top_k, bool(c.norm), float(c.scale), c.eps) if rs.eligible(lg, c.top_k, c.score, c.bias, c.scale) else None


class DeviceRouter(RouteOp):
    """the fused decode router (its scores and sizes: rocm/kernels/router_topk.takes); else the logits (decode GEMV, exact 16-bit products at prefill)
    and the one-launch scoring of the device (DeviceTable.route_launch); else the reference on fp32 rows"""
    OPS = "torch"

    @property
    def kernels(self):
        return self.be.K

    def whole(self, c):
        be, x = self.be, c.x
        tensor, R = be.xp.is_tensor, c.router
        if (c.n_routers == 1 and not tensor(c.scale) and caps.on_accel(x) and tensor(R) and R.dim() == 2 and R.is_floating_point() and R.device == x.device
                and len(x.shape) == 2 and 1 <= x.shape[0] <= 8 and x.shape[1] == R.shape[1] and self.kernels.available()):
            if R.dtype not in (be.xp.bfloat16, be.xp.float16):               # the launch reads 16-bit weights as stored
                R = cast_weight(get_ops("torch"), be.__dict__.setdefault("_f32w", {}), R, "float32")
            return self.kernels.moe_route(x, R, c.bias,
                                  top_k=c.top_k, score=c.score, norm=c.norm, scale=c.scale, eps=c.eps)
        return None

    def _wide(self, x):
        return x.float() if x.dtype == self.be.xp.float16 else x            # 16-bit residual stream: routers read an fp32 copy

    def _scored(self) -> bool:
        return self.be.DEVICE.route_launch == "route_triton"

    def logits(self, c):
        be, xp, x, router = self.be, self.be.xp, c.x, c.router
        if not (caps.on_accel(x) and len(x.shape) == 2 and c.n_routers == 1):
            return None
        dense = xp.is_tensor(router) and router.dim() == 2
        if dense and router.dtype == xp.bfloat16 and router.shape[1] == x.shape[1]:
            y = be.kern_shared("wdtype_mm").cut_mm(x, router)               # the same exact products and fp32 sums as below
            if y is not None:
                return y
        if self._scored():
            if not be.kern_shared("route_triton").route_ok(c.score, c.top_k, router.shape[0], c.scale, c.n_routers):
                return None
            if dense and x.shape[0] <= 8 and caps.on_accel(router):
                return fastops().dense_gemv(x, router, out_dtype=xp.float32)    # the GEMV upcasts both in registers (no x cast launch)
            w16 = w16_exact(be.__dict__.setdefault("_w16", {}), router, x.dtype) if x.shape[0] > 8 and x.dtype in (xp.float16, xp.bfloat16) else None
            if w16 is not None:                                             # prefill: 16-bit x 16-bit products are exact in fp32, fp32 accumulate
                return fastops().mm_f16_f32(x, w16)
            if xp.is_tensor(router):
                return x.float() @ cast_weight(get_ops("torch"), be.__dict__.setdefault("_f32w", {}), router, "float32").T
            return be._ref_call("linear", self._wide(x), weight=router).float()
        if not dense or (c.score == "sigmoid" and xp.is_tensor(c.scale)):
            return None
        if gemv_rows(be, int(x.shape[0]), router):    # decode-size rows: the GEMV widens the rows on load, not the prefill GEMM
            ft = fastops() if router.shape[1] >= 256 and _half_or_single(xp, router) else None
            return None if ft is None else ft.dense_gemv(x, router, out_dtype=xp.float32)
        if (x.shape[0] > 8 and x.dtype in (xp.float16, xp.bfloat16) and router.shape[1] == x.shape[1]
                and (router.dtype == x.dtype or (x.dtype == xp.float16 and f16_pair_ok(router)))):
            # an fp32 router (GGUF F32 ffn_gate_inp) runs as a transient fp16 hi/lo pair (~22-bit weights)
            ft = fastops()
            return ft.mm_f16_f32(x, router) if router.dtype == x.dtype else ft.mm_f16_f32w(x, router)
        if x.shape[0] > 8 and router.dtype == xp.bfloat16 and router.shape[1] == x.shape[1]:
            return be.kern_shared("wdtype_mm").mm_wdtype(x, router)             # prompt rows: exact products, fp32 sums, then the one launch of `epilogue`
        return None

    def epilogue(self, c, lg):
        """scores + top-k + weights in one Triton launch where it applies"""
        if self._scored():
            return self.be.kern_shared("route_triton").route(lg, top_k=c.top_k, score=c.score, norm=c.norm, scale=c.scale, bias=c.bias, eps=c.eps)
        y = decode_softmax(c, lg)
        if y is not None:
            return y
        tensor, bias = self.be.xp.is_tensor, c.bias
        if (caps.on_accel(lg) and c.score in ("softmax", "sigmoid", "sigmoid_stable") and not tensor(c.scale) and c.top_k <= 32 and lg.shape[1] <= 4096
                and (bias is None or (tensor(bias) and bias.numel() == lg.shape[1]))):
            return fastops().route_topk(lg, c.top_k, c.score, c.norm, c.scale, bias=bias, eps=c.eps)
        return None

    def reference(self, c):
        return self.be._ref_call("moe_route", self._wide(c.x), **c.kw())


# ---------------------------------------------------------------- add / rmsnorm / head clip
def _promoted(be, a, b, scale):
    """mixed float operands (an fp32 routed-MoE sum + a 16-bit shared expert) -> (sum | None, a, b), promoted explicitly first. Same values bit for bit
    (the promoted dtype is what the mixed kernel computes and stores in); the dynamic-cast elementwise path is 3-6x slower on one vendor"""
    xp = be.xp
    if not (xp.is_tensor(a) and xp.is_tensor(b) and a.dtype != b.dtype and a.dim() > 0 and b.dim() > 0 and a.is_floating_point() and b.is_floating_point()):
        return None, a, b
    rt = xp.result_type(a, b)
    if scale is None and rt == xp.float32 and a.shape == b.shape and caps.on_accel(a) and caps.on_accel(b):
        return be.kern_shared("fuse_triton").add_f32(a, b), a, b              # both widened on load: one launch instead of a cast + the add, same bits
    return None, a.to(rt), b.to(rt)


def device_add(be, a, b, *, scale):
    """a planned residual add + the following rmsnorm (and its fp16 copy) in one launch, the norm takes the stored result in `half_norm`; else the plain
    add, its operands promoted first where the device wants it (DeviceTable.promote_add)"""
    xp = be.xp
    k = getattr(be, "_k16_out", None)
    if k is not None and k() is b and a.dtype != xp.float32:
        b = b.float()                                   # a kept fp16 projection (exl3_kernels._keep16) + a non-fp32 row: the fp32 sum the cast output gave
    n = getattr(be, "_cur", None)
    if (scale is None and n is not None and n.block == "add" and caps.on_accel(a) and a.dim() == 2 and a.shape == b.shape and 1 <= a.shape[0] <= 8
            and a.dtype == xp.float32 and b.dtype in (xp.float16, xp.float32) and be.K.available()):
        nm = getattr(be, "_addn_plan", {}).get(n.id)
        nw = getattr(be, "_norm_w", {}).get(nm) if nm is not None else None
        if nw is not None and nw[0].shape[-1] == a.shape[-1]:
            r, y, y16 = be.kern("glue_triton").add_rmsw2(a, b, nw[0], nw[1])
            be._anm = (nm, weakref.ref(r), r._version, nw[1], nw[0], y, y16)   # taken only by that norm node, on this unmodified r, same weight
            return r
    if (scale is None and n is not None and n.block == "add" and caps.on_accel(a) and a.dim() == 2 and a.shape == b.shape
            and b.dtype == xp.float16 and (a.dtype == xp.float16 or a.dtype == xp.float32 and getattr(be, "_cur_half", False))
            and be.K.available() and caps.build(xp).fused_glue):    # 16-bit stream (a pass with prompt rows: under an fp32 residual), any row count
        nm = getattr(be, "_addn_plan", {}).get(n.id)
        nw = getattr(be, "_norm_w", {}).get(nm) if nm is not None else None
        if nw is not None and nw[0].shape[-1] == a.shape[-1]:
            r, y16 = be.kern("glue_triton").rms16(a, nw[0], nw[1], b=b)
            be._anm = (nm, weakref.ref(r), r._version, nw[1], nw[0], None, y16)
            return r
    if be.DEVICE.promote_add:
        y, a, b = _promoted(be, a, b, scale)
        if y is not None:
            return y
    return be._ref_call("add", a, b, scale=scale)


def norm_add_rmsnorm(be, x, y, weights, *, eps, offsets, wide):
    """(r = x + rmsnorm(y), rmsnorm(r) fp16) of [T, C] rows in one launch, r in fp32 (wide) or fp16: the bits of rows_rmsnorm(out16) + device_add. None outside the kernel"""
    xp, o = be.xp, get_ops("torch")
    if not (caps.on_accel(y) and y.dim() == 2 and x.shape == y.shape and be.K.available() and caps.build(xp).fused_glue):
        return None
    v, w = (norm_weight(o, be.__dict__.setdefault("_rmsw", {}), m, off) if off else m for m, off in zip(weights, offsets))
    if not all(xp.is_tensor(m) and m.dtype == xp.float32 and m.shape == y.shape[-1:] for m in (v, w)):
        return None
    return be.kern("glue_triton").rms16(x.float() if wide else x, w.contiguous(), eps[1], b=y, post=(v.contiguous(), eps[0]))


def half_norm(be, x, weight, eps, out16=False):
    """decode-row rmsnorm that also writes the fp16 copy the next EXL3 projections read (exl3_kernels.half_memo); a planned residual add right before
    it may have computed both already (device_add). An fp16 / bf16 row is widened inside the kernel instead of by a separate cast launch.
    out16 (rows of the 16-bit stream): the norm is stored in fp16 only and returned as such"""
    xp = be.xp
    w = weight if (weight.dtype == xp.float32 and weight.is_contiguous()) else weight.float().contiguous()
    cur = getattr(be, "_cur", None)
    nm = cur.weights.get("weight") if (cur is not None and cur.block == "rmsnorm") else None
    if nm is not None and nm in getattr(be, "_addn_plan", {}).values():
        be.__dict__.setdefault("_norm_w", {})[nm] = (w, float(eps))      # what the residual add before this norm fuses from the next step on
    hit, be._anm = getattr(be, "_anm", None), None
    if (hit is not None and nm is not None and hit[0] == nm and hit[1]() is x and hit[2] == x._version and hit[3] == float(eps)
            and hit[4] is w and (out16 or hit[5] is not None)):
        y, y16 = hit[5], hit[6]
        be._addn_hits = getattr(be, "_addn_hits", 0) + 1
    elif out16:
        return be.kern("glue_triton").rms16(x, w, float(eps))[1]
    else:
        y, y16 = be.kern("glue_triton").rmsw2(x.contiguous(), w, float(eps))
    if out16:
        return y16
    be._hm = (weakref.ref(y), y._version, y16)
    return y


def rows_rmsnorm(be, x, *, eps, weight, split, weight_offset, head_dim, scale, out16=False):
    """rmsnorm by rows: decode rows on the fused kernels, prefill rows (incl. per-head norms) on the portable / row kernels, else the shared Triton op"""
    xp = be.xp
    if weight is not None and weight_offset:
        weight = norm_weight(get_ops("torch"), be.__dict__.setdefault("_rmsw", {}), weight, weight_offset)
    if (out16 and weight is not None and split is None and head_dim is None and scale == 1.0 and x.dim() == 2 and x.dtype in (xp.float16, xp.float32)
            and weight.dim() == 1 and weight.dtype == xp.float32 and x.shape[-1] == weight.shape[-1] and caps.on_accel(x) and be.K.available()
            and caps.build(xp).fused_glue):
        return half_norm(be, x, weight, eps, out16=True)                      # 16-bit stream rows: the norm's own store is the fp16 one
    if (weight is not None and split is None and head_dim is None and x.dim() == 2 and 1 <= x.shape[0] <= 8 and x.shape[-1] == weight.shape[-1]
            and caps.on_accel(x) and be.K.available()):
        if scale == 1.0 and weight.dim() == 1 and (x.dtype == xp.float32 or weight.dtype == xp.float32):
            return be._rms_half(x, weight, eps)
        y = be.K.rmsnorm(x, weight, eps)
        return y if scale == 1.0 else y * float(scale)
    if split is None and x.dim() >= 2 and caps.on_accel(x) and be.K.available():
        w = be._ref_call("W", weight) if hasattr(weight, "fmt") else weight
        C = int(w.shape[-1]) if w is not None else int(head_dim or x.shape[-1])
        if x.shape[-1] % C == 0 and (w is None or w.dim() == 1):
            if (x.shape[0] > 8 and scale == 1.0 and w is not None and x.dim() == 2 and x.shape[-1] == C
                    and x.dtype in (xp.float32, xp.float16, xp.bfloat16) and w.dtype == xp.float32 and caps.build(xp).fused_glue):
                # prefill rows: widen fp16/bf16 inside the launch and write the fp16 copy the next EXL3 projection reads (one fp16 ulp from rmsw)
                y, y16 = be.kern("glue_triton").rmsw2(x.contiguous(), w.contiguous(), eps)
                be._hm = (weakref.ref(y), y._version, y16)
                return y
            from kyojin_core.ext.portable_glue import try_portable_rmsnorm
            xw = x if w is None or x.dtype == w.dtype else x.float()      # the core has one element type: widen 16-bit rows under fp32 weights
            flat = x.dim() == 2 and x.shape[-1] == C                     # a no-op view costs 1.2 us of host time per call
            whole = flat or xw.dim() == 2                        # [T, heads * C] goes in as it is: a strided view is not copied
            yp = try_portable_rmsnorm(xw if whole else xw.reshape(-1, C), w, eps, scale=scale, C=C)
            if yp is not None:
                yp = yp if whole else yp.reshape(x.shape)
                return yp.to(x.dtype) if x.dtype in (xp.float16, xp.bfloat16) else yp
    return be._ref_call("rmsnorm", x, eps=eps, weight=weight, split=split, head_dim=head_dim, scale=scale)   # per-head q / k norms, split


def scaled_rows_table(be, R, *, extent, table):
    """rel-bias table: prefill rows (> 8) written once in fp16 by one launch (bitwise the fp32 einsum's .half()); decode / verify rows: one launch or ref"""
    xp = be.xp
    rk = int(R.shape[-1]) if xp.is_tensor(R) and R.dim() == 3 else 0
    if rk >= 16 and rk & (rk - 1) == 0 and R.shape[0] > 8 and caps.on_accel(R) and be.K.available():
        tb = be._ref_call("W", table) if hasattr(table, "fmt") else table
        if xp.is_tensor(tb) and tb.dim() == 2 and tb.shape[0] >= extent and tb.shape[1] == rk:
            return be.K.bias_table16(R, tb, extent)
    if xp.is_tensor(R) and caps.on_accel(R):
        gs = be.kern("glue_small")
        if gs.rel_table_ok(R, table):
            return gs.rel_table(R, table, extent)
    return be._ref_call("rel_bias_table", R, extent=extent, table=table)


# ---------------------------------------------------------------- dense MLP / position scale / head clip
def swiglu_fused_ok(g) -> bool:
    """the one-launch silu(g) * u (portable_swiglu), at every row count: [4064, 19968] fp16 3.68 -> 0.58 ms (RTX 3090), 15.0 -> 2.3 ms (gfx1151), and one
    output array instead of four fp32 temporaries (929 -> 155 MiB)"""
    if not caps.on_accel(g):
        return False
    from kyojin_core.ext import portable_glue
    return portable_glue.has_portable_swiglu()


def scaled_positions(be, x, pos, *, alpha, floor):
    """log position scale: one launch instead of the 8-op chain where the kernel takes it (bit-identical), else the reference"""
    if "pos_scale" in be.DEVICE.row_ops and caps.on_accel(x):
        gs = be.kern("glue_small")
        if gs.pos_scale_ok(x, pos):
            return gs.pos_scale(x, pos, alpha=alpha, floor=floor)
    return be._ref_call("pos_scale", x, pos, alpha=alpha, floor=floor)
