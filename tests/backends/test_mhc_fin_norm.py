"""The prefill mHC finalize computes sumsq from the x it already reads (one-pass); the part[:, MP] column is not read."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
ft = pytest.importorskip("kyojin_core.backends.fastops_triton")


@pytest.mark.parametrize("path", ["pre", "residual"])
def test_prefill_fin_norm_computes_ss_from_x(monkeypatch, path):
    T, hc, D = 40, 4, 512
    g = torch.Generator(device="cuda").manual_seed(0)
    dt = torch.bfloat16
    xp = (torch.randn(T, hc, D, device="cuda", generator=g) * 0.2).to(dt)
    out0 = (torch.randn(T, D, device="cuda", generator=g) * 0.2).to(dt)
    post0 = torch.rand(T, hc, device="cuda", generator=g) * 0.5
    comb0 = torch.rand(T, hc, hc, device="cuda", generator=g) / hc
    fn = torch.randn(2 * hc + hc * hc, hc * D, device="cuda", generator=g) * 0.05
    base = torch.randn(2 * hc + hc * hc, device="cuda", generator=g) * 0.1
    scale = torch.rand(3, device="cuda", generator=g)
    norm = torch.randn(D, device="cuda", generator=g).to(dt)
    kw = dict(hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, fn=fn, base=base, scale=scale,
              norm_eps=1e-6, norm_w=norm, eps_mode="inside")
    call = (lambda: ft.hc_residual_pre(xp, post0, out0, comb0, **kw)) if path == "residual" else (lambda: ft.hc_pre(xp, **kw))
    ref = call()
    real = ft.hc_mix_prefill

    def poisoned(x2, fn_, M, MP, **k):
        part = real(x2, fn_, M, MP, **k)
        part[:, MP] = float("nan")
        return part

    monkeypatch.setattr(ft, "hc_mix_prefill", poisoned)
    got = call()
    for a, b in ((a, b) for a, b in zip(got, ref) if b is not None):              # pre: only written for a caller with pre_in
        assert torch.isfinite(a.float()).all()
        torch.testing.assert_close(a, b, rtol=0, atol=0)
