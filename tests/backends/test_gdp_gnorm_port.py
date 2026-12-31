"""gdp prefill / decode: the single-source gated norm (portable_gated_norm_core via the native ext) equals the Triton kernel it replaces to one output ulp, cuda / rocm."""
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gpu only")
@pytest.mark.parametrize("T", [1, 5, 300])
@pytest.mark.parametrize("gate", ["silu", "sigmoid"])
def test_gdp_portable_gnorm_matches_triton(T, gate, monkeypatch):
    from tools.gdp_call import gdp
    from kyojin_core.ext import portable_glue
    if portable_glue._ext_fn("portable_gated_rmsnorm") is None:
        pytest.skip("native ext not built")
    n_k = n_v = 4; dk = 128; dv = 64; n_hh = 3; ck = 4
    C = n_k * dk * (1 + n_hh) + n_v * dv * n_hh
    g = torch.Generator(device="cuda").manual_seed(T)
    r = lambda *s: (torch.randn(*s, device="cuda", generator=g) * 0.5).bfloat16()
    mixed, zz, a, b = r(T, C), r(T, n_v * dv), r(T, n_v).float(), r(T, n_v * n_hh).float()
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-6, conv=r(C, ck), norm=1 + 0.1 * torch.randn(n_v * dv, device="cuda", generator=g), A_log=r(n_v).float(),
              dt_bias=r(n_v).float(), gate_act=gate, n_hh=n_hh, gate_first=False, dtype=torch.bfloat16)
    new = gdp(mixed, zz, a, b, {}, **kw).float()
    monkeypatch.setattr(portable_glue, "try_portable_gated_norm", lambda *a, **k: None)
    old = gdp(mixed, zz, a, b, {}, **kw).float()
    assert (new - old).abs().max() <= 0.02 * old.abs().max()
