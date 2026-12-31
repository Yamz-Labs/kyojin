"""portable_hc_norm (one grouped (1 + w) norm core for cuda / hip / Metal) == the torch chain (GPU only)"""
import pytest
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _get(dt, R, hc, D, wdt, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed + R)
    x = (torch.randn(R, hc, D, device="cuda", generator=g) * 3).to(dt)
    w = (torch.randn(hc, D, device="cuda", generator=g) * 0.3).to(wdt)
    return x, w


def _ref(x, w, eps):
    xf = x.float()
    rs = torch.rsqrt(xf.square().mean(-1) + eps)
    return rs, xf * rs[..., None] * (1.0 + w.float())


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("wdt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("R,hc,D", [(1, 3, 3072), (5, 4, 192), (33, 3, 3071), (70, 4, 1024)])
def test_rows_and_cast(dt, wdt, R, hc, D):
    from kyojin_core.ext import portable_glue
    x, w = _get(dt, R, hc, D, wdt)
    got = portable_glue.try_portable_hc_norm(x, w, 1e-6)
    if got is None:
        pytest.skip("kyojin_ext not built")
    n32, nf = got
    rs, ref = _ref(x, w, 1e-6)
    torch.testing.assert_close(n32, ref, rtol=1e-5, atol=1e-6)
    assert torch.equal(nf, n32.reshape(R, hc * D).to(dt))          # the 16-bit copy is the cast of the fp32 rows
    rs_got, nf2 = portable_glue.try_portable_hc_norm(x, w, 1e-6, rs_only=True, nf_dtype=torch.float16)
    torch.testing.assert_close(rs_got, rs.reshape(-1), rtol=1e-5, atol=1e-8)
    assert nf2.dtype == torch.float16
    r3 = portable_glue.try_portable_hc_norm(x, w, 1e-6, rs_only=True, nf_dtype=False)
    assert r3[1] is None and torch.equal(r3[0], rs_got)


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("odt", ["same", "fp32"])
@pytest.mark.parametrize("R,hc,D", [(1, 3, 3072), (33, 4, 1023)])
def test_folded_residual(dt, odt, R, hc, D):
    from kyojin_core.ext import portable_glue
    xp, w = _get(dt, R, hc, D, torch.bfloat16, seed=3)
    g = torch.Generator(device="cuda").manual_seed(9)
    post = torch.rand(R, hc, device="cuda", generator=g) * 2
    out = torch.randn(R, D, device="cuda", generator=g).to(dt if odt == "same" else torch.float32)
    x = torch.empty_like(xp)
    got = portable_glue.try_portable_hc_norm(x, w, 1e-6, res=(xp, post, out))
    if got is None:
        pytest.skip("kyojin_ext not built")
    ref_x = torch.addcmul(xp.double(), post.double()[..., None], out.double()[:, None, :]).float().to(dt)
    assert (x.float() - ref_x.float()).abs().max() <= 2 * torch.finfo(dt).eps * ref_x.float().abs().max()
    _, ref = _ref(x, w, 1e-6)                                      # normalises the STORED stream
    torch.testing.assert_close(got[0], ref, rtol=1e-5, atol=1e-6)
