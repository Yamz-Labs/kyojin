"""The exact split prep of the gated DeltaProduct chunk path (sliding-window conv kernel) is bit-identical to the reference mx chain."""
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.mark.parametrize("T", [64, 77, 300])
def test_gdp_prep_exact_equals_chain(T, monkeypatch):
    if not mx.metal.is_available():
        pytest.skip("gpu only")
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    from kyojin_core.ext.mlx import gdn_fuse as GF
    nk = nv = 4; dk = 128; dv = 64; nh = 3; ck = 4
    C = nk * dk * (1 + nh) + nv * dv * nh
    mx.random.seed(T)
    r = lambda *s: (mx.random.normal(s) * 0.5).astype(mx.bfloat16)
    mixed, hist, conv, zz, a, b = r(T, C), r(3, C), r(C, ck), r(T, nv * dv), r(T, nv), r(T, nv * nh)
    S = mx.zeros((1, nv, dv, dk), mx.float32)
    kw = dict(n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=ck, eps=1e-6, conv=conv, A_log=r(nv).astype(mx.float32), dt_bias=r(nv).astype(mx.float32),
              norm=mx.ones((nv * dv,), mx.float32), gate_act="silu", n_hh=nh, gate_first=False)
    monkeypatch.setattr(GF, "_gdp_fused_ok", lambda *a, **k: False)
    monkeypatch.setattr(GF, "_gdp_front_ok", lambda *a: False)             # the launches of a GPU without tensor units (with them: test_gdp_front)
    y1 = GF.GDP.rows((mixed, zz, a, b), hist, S, None, **kw)
    monkeypatch.setattr(GF, "_gdp_prep_ok", lambda *a: False)
    y0 = GF.GDP.rows((mixed, zz, a, b), hist, S, None, **kw)
    mx.eval(y0, y1)
    assert all(bool(mx.array_equal(u, v)) for u, v in zip(y0, y1))
