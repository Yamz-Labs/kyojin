"""The fused mHC site blocks (graph/hc_fused over the device kit) == the composite of the unfused reference blocks, at decode and prefill row counts."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
pytest.importorskip("kyojin_core.backends.fastops_triton")

from kyojin_core.backends.torch_fastops import TorchFastOps  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph import hc_block as HB  # noqa: E402


class Fused(TorchFastOps, TorchRef):
    pass


def _case(T, hc, D, dt, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    M = (2 + hc) * hc
    site = dict(hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, fn=r(M, hc * D) * 0.02, base=r(M) * 0.1, scale=r(3).abs())
    return dict(x=r(T, hc, D).to(dt), out=r(T, D).to(dt), post=r(T, hc).abs(), comb=r(T, hc, hc).abs() / hc, pre=r(T, hc).abs(), norm=(1 + 0.1 * r(D)).to(dt)), site


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["inside", "outside_sqrt"])
@pytest.mark.parametrize("T,hc,D", [(1, 4, 2048), (5, 2, 777), (12, 4, 512), (40, 4, 512), (40, 8, 256)])
def test_site_is_the_composite(T, hc, D, mode, dt):
    c, site = _case(T, hc, D, dt)
    k = dict(site, eps_mode=mode, norm_eps=1e-6, norm=c["norm"])
    be, ref = Fused("cuda"), TorchRef("cuda")
    assert be.fused_ok(hc, c["x"], dict(site, eps_mode=mode), c["norm"])
    res = (c["x"], c["post"], c["out"], c["comb"])
    s = ref.hc_residual(*res)
    pairs = [(be.hc_pre_norm(c["x"], **k), HB.pre_norm(ref, c["x"], **k)), (be.hc_pre_norm_ext(c["x"], c["pre"], **k), HB.pre_norm(ref, c["x"], c["pre"], **k)),
             (be.hc_residual_pre_norm(*res, **k), (s, *HB.pre_norm(ref, s, **k))), (be.hc_residual_pre_norm_ext(*res, c["pre"], **k), (s, *HB.pre_norm(ref, s, c["pre"], **k)))]
    for got, want in pairs:
        assert len(got) == len(want)
        for a, b in zip(got, want):
            assert a.shape == b.shape and a.dtype == b.dtype
            assert (a.float() - b.float()).abs().max() <= 2e-2 * b.float().abs().max()
