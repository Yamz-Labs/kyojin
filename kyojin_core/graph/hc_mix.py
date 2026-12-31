# SPDX-License-Identifier: MIT
"""The gated hyper-connection mix over fused launches, one plan and one eligibility rule for every device (array form: block_math.hc_gated_mix):
grouped (1 + w) RMSNorm -> silu(down / hc) [+ inject gate 2 sigmoid(inject / hc)] -> sigmoid(up) * normed stream -> mean over the streams.

`k` is the device's kit:
  g                                the launcher of graph/glue_ops (the norm launch)
  any_format                       a projection weight may be a stored format (linear takes it), not only a dense matrix
  min_gates                        the norm launch takes the residual from this many gates (rows * streams)
  lanes                            the combine that recomputes the normed rows from the stream takes D % lanes == 0
  plan(s, x)                       decode or prefill (s.few), the dtype of the projections' operand (s.nf_dtype; False: they read the stream); may place s.down / s.up / s.inject
  linear(s, v, w)                  one projection
  weights                          the cache of the derived weights (dict)
  silu(s, raw), gate(s, raw)       the two epilogues; split(s, raw) both, of the joint projection
  combine(s, up_g, x, n)           mean_h(sigmoid(up_g) * normed)
and, where the device has the fused kernel (None = not for this site):
  norm_down(s, x, eps, res)        one row, norm + down + inject: (mix, inject gate, normed rows[, the new stream x + post * out of res])
  read(s, x, eps, res)             many rows, one pass over the stream: (mix, inject gate or None, per-row rms factors); x is filled when res is given
  whole(s, x, n, nf)               everything after the norm: the block's result
  down(s, x, n, nf)                the projections with their epilogue: (mix, inject gate or None)
  up(s, mix, x, n)                 up projection + combine"""
from __future__ import annotations

from types import SimpleNamespace

from . import glue_ops as GO
from .ops import get_ops
from .weight_cache import joined


def _dense(g, w, shape=None) -> bool:
    """w is a dense matrix of a stream dtype on the device [of this shape; None = any]"""
    return GO._stream(g, w, 2) and (shape is None or all(a is None or a == b for a, b in zip(shape, w.shape)))


def site(k, x, use_combine, norm, down, up, inject):
    """the plan of one call, None outside the kernels' contract"""
    g = k.g
    if not (GO._stream(g, x, 3) and GO.size(x) and GO._stream(g, norm)):
        return None
    T, hc, D = x.shape
    K, inj = hc * D, bool(use_combine)
    if hc > 8 or D > 8192 or GO.size(norm) != K or (inj and inject is None):
        return None
    dense_down = _dense(g, down, (None, K))
    R = int(down.shape[0]) if dense_down else 0
    dense = dense_down and _dense(g, up, (K, R))
    dense_inj = inj and _dense(g, inject, (hc, K))
    if not k.any_format and not (dense and dense_inj == inj):
        return None
    s = SimpleNamespace(T=T, hc=hc, D=D, K=K, R=R, inj=inj, norm=norm, down=down, up=up, inject=inject if inj else None, dense=dense, dtype=x.dtype, nf_dtype=x.dtype, few=False)
    k.plan(s, x)
    s.joint = dense_down and dense_inj and s.inject.dtype == s.down.dtype
    s.rs_only = not s.few and T > 8 and D % k.lanes == 0                 # prefill: per-row rms factors, no fp32 copy of the normed stream
    return s


def cat(k, s):
    """[down | inject] rows for the joint projection, built once per weight pair"""
    return joined(get_ops(k.g.ops), k.weights, s.down, s.inject)


def _down(k, s, x, n, nf):
    """(silu mix, inject gate or None)"""
    hit = k.down(s, x, n, nf)
    if hit is not None:
        mix, inj = hit
    elif s.joint:
        mix, inj = k.split(s, k.linear(s, nf, cat(k, s)))
    else:
        mix, inj = k.silu(s, k.linear(s, nf, s.down)), None
    if s.inj and inj is None:
        inj = k.gate(s, k.linear(s, nf, s.inject))
    return mix, inj


def gated_mix(k, x, *, hc, eps, use_combine=True, norm, down, up, inject=None, res=None):
    """x [T, hc, D] -> mixed [T, D] (and the inject gate [T, hc] when use_combine); None outside the contract. res = (xp, post, out): x is the output buffer of
    the residual xp + post * out, folded into the norm launch"""
    r = _mix(k, x, hc=hc, eps=eps, use_combine=use_combine, norm=norm, down=down, up=up, inject=inject, res=res)
    return None if r is None else r[1]


def _mix(k, x, *, hc, eps, use_combine=True, norm, down, up, inject=None, res=None):
    """gated_mix -> (the stream it read, the block's result)"""
    x = k.g.flat(x) if GO._stream(k.g, x, 3) else x
    s = site(k, x, use_combine, norm, down, up, inject)
    if s is None:
        return None
    first = k.norm_down(s, x, eps, res) if res is None or s.T == 1 else None
    if first is None and s.rs_only:
        first = k.read(s, x, eps, res)
    if first is not None:
        mix, inj, n, *new = first
        x = new[0] if new else x
    else:
        if res is not None and s.T * s.hc < k.min_gates:
            return None
        normed = GO.hc_norm(k.g, x, norm, eps, rs_only=s.rs_only, nf_dtype=s.nf_dtype, res=res)
        if normed is None:
            return None
        n, nf, *new = normed
        x = new[0] if new else x
        out = k.whole(s, x, n, nf)
        if out is not None:
            return x, out
        mix, inj = _down(k, s, x, n, nf)
    mixed = k.up(s, mix, x, n)
    if mixed is None:
        mixed = k.combine(s, k.linear(s, mix, s.up), x, n)
    return x, ((mixed, inj) if s.inj else mixed)


def residual_gated_mix(k, xp, post, out, dtype=None, **kw):
    """the no-comb residual xp + post * out (stored in `dtype`, default the block hc_residual's), then gated_mix on the new stream, ONE norm pass: (new stream, the mix's result), None outside the
    contract. Bitwise the two calls on a 16-bit stream"""
    g = k.g
    if not ((g.norm_extras or g.norm_res) and GO._stream(g, xp, 3) and GO._stream(g, out, 2) and GO._stream(g, post)
            and tuple(out.shape) == (xp.shape[0], xp.shape[2]) and GO.size(post) == xp.shape[0] * xp.shape[1]):
        return None
    x = k.stream(xp, dtype or (xp.dtype if xp.dtype == g.xp.float16 else g.promote(xp, post, out)))
    return None if x is None else _mix(k, x, res=(xp, post, out), **kw)


class GatedMixBlocks:
    """the block hc_gated_mix and the step-compiler pattern hc_res_mix over `mix_kit()` (None: no kernels here)"""

    def mix_kit(self):
        return None

    def _mix_reference(self, x, **kw):
        return super().hc_gated_mix(x, **kw)

    def hc_gated_mix(self, x, *, hc, eps, use_combine=True, norm, down, up, inject=None):
        k, kw = self.mix_kit(), dict(hc=hc, eps=eps, use_combine=use_combine, norm=norm, down=down, up=up, inject=inject)
        r = None if k is None else gated_mix(k, x, **kw)
        return self._mix_reference(x, **kw) if r is None else r

    def hc_residual_gated_mix(self, x, post, out, **kw):
        """(new stream, mix outputs), None outside the kernels' contract"""
        k = self.mix_kit()
        return None if k is None else residual_gated_mix(k, x, post, out, **kw)
