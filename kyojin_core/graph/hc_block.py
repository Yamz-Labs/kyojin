"""Backend-neutral composition of the fused mHC sites out of the unfused blocks (hc_gates / hc_collapse / hc_residual / rmsnorm): the fallback of MlxMhcFused and TorchFastOps."""
from __future__ import annotations

from functools import partial

from kyojin_core.graph import block_math as BM


class HyperStreamBlocks:
    """hyper_connection / hc_residual / hyper_head as compositions of graph/block_math over the backend's `OPS`; a backend's kernel method wins.
    `_hc_mix(xr, fn)` = the gate GEMM hook (None: OPS.mm32)."""
    _hc_mix = None
    widens = True               # the residual without comb of a stream wider than fp16 takes the dtype its operands promote to (False: the stream's, always)

    @classmethod
    def _hc_gates(cls, x, hc, eps, hc_eps, fn, base, scale, magnitude, head=False, eps_mode="inside"):
        return BM.hc_gates(cls.OPS, x, hc=hc, eps=eps, hc_eps=hc_eps, fn=fn, base=base, scale=scale, magnitude=magnitude, head=head,
                           eps_mode=eps_mode, mix_fn=cls._hc_mix)

    @classmethod
    def _stream_sum_norm(cls, x, pre, eps, norm):
        return BM.rms_norm(cls.OPS, (x * pre[:, :, None]).sum(1), None, eps, cast_f32=True) * norm

    @classmethod
    def _identity_site(cls, x, fn, base, scale, norm, *, hc, eps, hc_eps, magnitude):
        pre, post = cls._hc_gates(x, hc, eps, hc_eps, fn, base, scale, magnitude)
        return post, cls._stream_sum_norm(x, pre, eps, norm)

    def hyper_connection(self, x, *, hc, eps, hc_eps, magnitude, fn, base, scale, norm):
        site = partial(self._identity_site, hc=hc, eps=eps, hc_eps=hc_eps, magnitude=magnitude)
        return self.OPS.fused(("hc_site", type(self), int(hc), float(eps), float(hc_eps), float(magnitude)), site)(x, fn, base, scale, norm)

    def residual_widens(self, x, comb) -> bool:
        return comb is None and self.widens and self.OPS.dtype_of(x) != "float16"

    def hc_residual(self, x, post, out, comb=None):
        if self.residual_widens(x, comb):
            return x + post[:, :, None] * out[:, None, :]
        wd = "float64" if self.OPS.dtype_of(x) == "float64" else "float32"      # mHC (SGLang _mhc_post_torch) / 16-bit stream: fp32 math (fp64 stays fp64), result in the stream dtype
        return self.OPS.fused(("hc_residual", comb is None, wd), partial(BM.hc_post, self.OPS, wd=wd))(x, post, out, *(() if comb is None else (comb,)))

    def hyper_head(self, x, *, hc, eps, hc_eps, fn, base, scale, norm, eps_mode="inside"):
        pre, _ = self._hc_gates(x, hc, eps, hc_eps, fn, base, scale, 0.0, head=True, eps_mode=eps_mode)
        return self._stream_sum_norm(x, pre, eps, norm)


def pre_norm(be, x, pre_in=None, *, norm_eps, norm=None, **g):
    """gates -> collapse (own pre, or the caller's `pre_in`) -> rmsnorm: (y, post, comb), or (y, pre, post, comb) with pre_in"""
    pre, post, comb = be.hc_gates(x, **g)
    y = be.rmsnorm(be.hc_collapse(x, pre if pre_in is None else pre_in, hc=g["hc"]), eps=norm_eps, weight=norm)
    return (y, post, comb) if pre_in is None else (y, pre, post, comb)


def residual_pre_norm(be, xp, post0, out0, comb0, pre_in=None, **k):
    """hc_residual then the site above (through the backend's own fused block): (s, *pre_norm outputs)"""
    s = be.hc_residual(xp, post0, out0, comb0)
    return (s, *(be.hc_pre_norm(s, **k) if pre_in is None else be.hc_pre_norm_ext(s, pre_in, **k)))
