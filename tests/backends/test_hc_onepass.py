import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
ft = pytest.importorskip("kyojin_core.backends.fastops_triton")
from kyojin_core.backends.torch_ref import TorchRef


@pytest.mark.parametrize("T,hc,D,dt", [(64, 4, 3072, torch.float16), (40, 4, 1000, torch.float32), (33, 2, 512, torch.bfloat16)])
def test_onepass_matches_reference(monkeypatch, T, hc, D, dt):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(T, hc, D, device="cuda", generator=g).to(dt)
    fn = torch.randn(2 * hc, hc * D, device="cuda", generator=g) * 0.02
    base = torch.randn(2 * hc, device="cuda", generator=g) * 0.1
    scale = torch.tensor([0.7, 1.3], device="cuda")
    norm = 1 + 0.1 * torch.randn(D, device="cuda", generator=g)
    kw = dict(hc=hc, eps=1e-5, hc_eps=1e-6, magnitude=2.0, fn=fn, base=base, scale=scale, norm=norm)
    assert ft._hc_onepass(T, hc, D)
    post, out = ft.hyper_connection(x, **kw)
    rp, ro = TorchRef().hyper_connection(x.float(), **kw)
    assert out.dtype == dt and out.shape == (T, D) and post.shape == (T, hc)
    tol = 2e-2 if dt != torch.float32 else 1e-4
    torch.testing.assert_close(post, rp.float(), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out.float(), ro.float(), rtol=tol, atol=tol)


def test_onepass_off_for_decode_and_wide_rows():
    assert not ft._hc_onepass(8, 4, 3072)
    assert not ft._hc_onepass(64, 4, 16384)


@pytest.mark.parametrize("T,dt", [(1, torch.float16), (4, torch.float16), (1, torch.float32), (7, torch.bfloat16)])
def test_decode_finalize_one_read_matches_chunked(monkeypatch, T, dt):
    """decode rows (split-K part + finalize): the one-read finalize (row in registers) gives the chunked finalize's post bit for bit and its
    out up to the order of the D sum of squares, and stays within the reference tolerance"""
    hc, D = 4, 3072
    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(T, hc, D, device="cuda", generator=g).to(dt)
    fn = torch.randn(2 * hc, hc * D, device="cuda", generator=g) * 0.02
    base = torch.randn(2 * hc, device="cuda", generator=g) * 0.1
    scale = torch.tensor([0.7, 1.3], device="cuda")
    norm = 1 + 0.1 * torch.randn(D, device="cuda", generator=g)
    kw = dict(hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, fn=fn, base=base, scale=scale, norm=norm)
    assert not ft._hc_onepass(T, hc, D) and hc * 4096 <= ft._HC_FIN_ONE_ELEMS
    p1, o1 = ft.hyper_connection(x, **kw)
    monkeypatch.setattr(ft, "_HC_FIN_ONE_ELEMS", 0)
    p0, o0 = ft.hyper_connection(x, **kw)
    assert torch.equal(p0, p1)
    ulp = {torch.float32: 2e-6, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dt]
    assert ((o1.float() - o0.float()).abs() <= ulp * o0.float().abs() + 1e-6).all()
    rp, ro = TorchRef().hyper_connection(x.float(), **kw)
    tol = 2e-2 if dt != torch.float32 else 1e-4
    torch.testing.assert_close(o1.float(), ro.float(), rtol=tol, atol=tol)
