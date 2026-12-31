"""CPU parity: the neutral hc_block composites == the unfused chain, on the torch reference backend."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.graph import hc_block as HB


def _args(T=3, hc=4, H=16):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    k = dict(hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=1.0, iters=3, fn=r(2 * hc + hc * hc, hc * H) * 0.1, base=r(2 * hc + hc * hc), scale=torch.ones(3), eps_mode="inside")
    return r(T, hc, H), r(T, hc), r(T, H), r(T, hc, hc), r(T, hc), k


def test_pre_norm_and_residual_match_chain():
    be = TorchRef()
    x, post0, out0, comb0, pre_in, k = _args()
    pre, post, comb = be.hc_gates(x, **k)
    y_ref = be.rmsnorm(be.hc_collapse(x, pre, hc=4), eps=1e-6, weight=None)
    y, p2, c2 = HB.pre_norm(be, x, norm_eps=1e-6, **k)
    assert torch.equal(y, y_ref) and torch.equal(p2, post) and torch.equal(c2, comb)
    ye, pe, p3, c3 = HB.pre_norm(be, x, pre_in, norm_eps=1e-6, **k)
    assert torch.equal(ye, be.rmsnorm(be.hc_collapse(x, pre_in, hc=4), eps=1e-6, weight=None)) and torch.equal(pe, pre)
    be.hc_pre_norm = lambda s, **kw: HB.pre_norm(be, s, **kw)
    be.hc_pre_norm_ext = lambda s, pi, **kw: HB.pre_norm(be, s, pi, **kw)
    s = be.hc_residual(x, post0, out0, comb0)
    out = HB.residual_pre_norm(be, x, post0, out0, comb0, norm_eps=1e-6, **k)
    assert torch.equal(out[0], s) and torch.equal(out[1], HB.pre_norm(be, s, norm_eps=1e-6, **k)[0])
    assert len(HB.residual_pre_norm(be, x, post0, out0, comb0, pre_in, norm_eps=1e-6, **k)) == 5
