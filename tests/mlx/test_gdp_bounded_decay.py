"""gated DeltaProduct with a lower bound on its log decay, and the router whose selection bias is added to the logits: the Metal kernels == the array forms."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import gdn_fuse as GF  # noqa: E402


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


@pytest.mark.parametrize("T", [1, 5])
@pytest.mark.parametrize("bound", [None, -0.3])
def test_every_row_path_of_the_product_applies_the_bound(T, bound, monkeypatch):
    r = np.random.default_rng(3)
    D, nk, dk, dv, hh = 64, 4, 128, 64, 3
    C = nk * dk * (1 + hh) + nk * hh * dv
    f = lambda *s, sc=1.0: mx.array((r.standard_normal(s) * sc).astype(np.float32))  # noqa: E731
    w = dict(qkv=f(C, D, sc=.1), z=f(nk * dv, D, sc=.1), a=f(nk, D, sc=.3), b=f(nk * hh, D, sc=.1), conv=f(C, 4, sc=.5), A_log=f(nk), dt_bias=f(nk), norm=1 + f(nk * dv, sc=.1),
             o=f(D, nk * dv, sc=.1))
    kw = dict(n_k=nk, n_v=nk, dk=dk, dv=dv, conv_k=4, eps=1e-5, n_hh=hh, gate_first=True, **w)
    x = f(T, D)

    def run(lb):
        st, be = {}, MLXBackend()
        return np.concatenate([np.array(be.gdn(x, state=st, lower_bound=lb, **kw)) for _ in range(3)])
    one = run(bound)
    monkeypatch.setattr(GF, "_gdp_fused_ok", lambda *a: False)
    ref = run(bound)
    assert np.abs(one - ref).max() < 2e-3 * np.abs(ref).max()
    if bound is not None:
        assert np.abs(run(None) - ref).max() > 1e-2 * np.abs(ref).max()


@pytest.mark.parametrize("T", [1, 5, 40])
def test_logit_space_bias_selects_on_logits_and_weighs_by_score(T):
    r = np.random.default_rng(T)
    E, H, K, scale = 512, 64, 10, 3.16
    x, w = r.standard_normal((T, H)).astype(np.float32), (r.standard_normal((E, H)) * .3).astype(np.float32)
    bias = r.uniform(-2, 2, E).astype(np.float32)
    route = lambda score: MLXBackend().moe_route(mx.array(x), top_k=K, score=score, norm=True, scale=scale, router=mx.array(w), bias=mx.array(bias))  # noqa: E731
    sel, wt = (np.array(v) for v in route("sigmoid_logit"))
    lg = x.astype(np.float64) @ w.T
    ids = np.argsort(-(lg + bias), axis=-1, kind="stable")[:, :K]
    sc = np.take_along_axis(1 / (1 + np.exp(-lg)), ids, -1)
    if T <= 8:                                                # decode rows: exact
        assert np.array_equal(sel, ids)
        assert np.abs(wt - sc / sc.sum(-1, keepdims=True) * scale).max() < 1e-5
    keys = np.take_along_axis(lg + bias, sel.astype(np.int64), -1)          # prompt rows: any swap is a near tie of the fp32 matrix product
    assert np.abs(keys - np.take_along_axis(lg + bias, ids, -1)).max() < 5e-3
    assert np.mean(np.array(route("sigmoid")[0]) == ids) < 0.5
