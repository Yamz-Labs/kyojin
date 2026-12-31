"""mHC gates finalize: the ONE `portable_hc_gates_fin_core` (cuda / hip ext) behind fastops_triton.hc_gates == the torch reference op order (block_math.mhc_gates)."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a cuda / hip device")


@pytest.mark.parametrize("T", [1, 5, 40])
@pytest.mark.parametrize("hc,D,iters,mode", [(4, 2048, 20, "inside"), (4, 777, 20, "outside_sqrt"), (2, 512, 5, "inside"), (8, 256, 10, "inside"), (3, 384, 3, "inside")])
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_hc_gates_fin_matches_reference(T, hc, D, iters, mode, dt):
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.ext import portable_glue as pg
    from kyojin_core.graph.block_math import mhc_gates
    from kyojin_core.graph.ops import get_ops

    if pg._ext_fn("portable_hc_gates_fin") is None:
        pytest.skip("portable ext not built")
    g = torch.Generator(device="cuda").manual_seed(7)
    M = 2 * hc + hc * hc
    x = (torch.randn(T, hc, D, device="cuda", generator=g) * 2).to(dt)
    fn = torch.randn(M, hc * D, device="cuda", generator=g) * 0.02
    base = torch.randn(M, device="cuda", generator=g) * 0.3
    scale = torch.tensor([0.5, 0.7, 0.9], device="cuda")
    kw = dict(hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=iters, fn=fn, base=base, scale=scale, eps_mode=mode)
    got = F.hc_gates(x, **kw)
    ref = mhc_gates(get_ops("torch"), x, **kw)
    for a, b in zip(got, ref):
        assert a.shape == b.shape
        # T > 8 takes the prefill partials (a different fp32 accumulation order than the reference matmul, ~1e-3 on the base too); the finalize itself is checked at T <= 8
        tol = (2e-4, 2e-5) if T <= 8 else (5e-3, 5e-3)
        torch.testing.assert_close(a, b, rtol=tol[0], atol=tol[1])
