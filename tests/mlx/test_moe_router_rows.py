"""MoE routing of more than 8 rows (the verify rows of several sessions in one pass): a row has the bits it has in its own session's pass, on the single-router
path (rowdot + select) and on the multi-router one (tiled scores + select), and both match a plain fp64 reference."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)


@pytest.fixture(autouse=True)
def _gpu():
    """the kernel routes are GPU routes"""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)

from kyojin_core.backend import get_backend  # noqa: E402
from kyojin_core.ext.mlx import moe_router_select as RS  # noqa: E402

H, E, K = 512, 96, 6
ROWS = [1, 4, 8, 9, 16, 32, 40, 64]


def _case(T, n_routers, dt, seed=0):
    rng = np.random.default_rng(seed)
    dtype = getattr(mx, dt)
    x = mx.array(rng.standard_normal((T, H)).astype(np.float32)).astype(dtype)
    w = mx.array((rng.standard_normal((n_routers * E, H)) * 0.05).astype(np.float32)).astype(dtype)
    bias = mx.array((rng.standard_normal(E) * 0.1).astype(np.float32))
    scale = mx.array(rng.uniform(0.5, 2.0, E).astype(np.float32))
    mx.eval(x, w, bias, scale)
    return x, w, bias, scale


def _np(a):
    return np.array(a.astype(mx.float32), dtype=np.float64)


def _check(ids, wts, score, pick, scale, den_of):
    ids, wts = np.array(ids), np.array(wts)
    sel = np.argsort(-pick, axis=-1, kind="stable")[:, :K]
    ref = np.take_along_axis(score, sel, -1)
    if den_of is not None:
        ref = ref / den_of(ref.sum(-1, keepdims=True))
    ref = ref * scale[sel]
    assert np.array_equal(np.sort(ids, -1), np.sort(sel, -1))
    np.testing.assert_allclose(np.take_along_axis(wts, np.argsort(ids, -1), -1), np.take_along_axis(ref, np.argsort(sel, -1), -1), rtol=2e-4, atol=1e-6)


def _alone(route, x):
    """the same rows, 4 at a time (one session's verify rows)"""
    parts = [route(x[i:i + 4]) for i in range(0, x.shape[0], 4)]
    return [np.concatenate([np.array(p[j]) for p in parts]) for j in (0, 1)]


@pytest.mark.parametrize("T", ROWS)
@pytest.mark.parametrize("n_routers", [1, 2, 3, 4])
@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("norm", [True, False])
def test_multi_router_rows(T, n_routers, dt, norm):
    x, w, bias, scale = _case(T, n_routers, dt, seed=T * 10 + n_routers)

    def route(v):
        return RS.rowsel_multi(v, w, bias, scale, n_routers, K, norm)
    ids, wts = route(x)
    mx.eval(ids, wts)
    assert ids.shape == wts.shape == (T, K)
    lg = _np(x) @ _np(w).T
    sc = sum(1.0 / (1.0 + np.exp(-lg[:, r * E:(r + 1) * E])) for r in range(n_routers))
    _check(ids, wts, sc, sc + _np(bias), _np(scale), (lambda t: np.where(t != 0, t, 1.0)) if norm else None)
    a_ids, a_wts = _alone(route, x)
    assert np.array_equal(np.array(ids), a_ids) and np.array_equal(np.array(wts), a_wts)


@pytest.mark.parametrize("T", [9, 16])
def test_multi_router_through_the_block(T):
    x, w, bias, scale = _case(T, 2, "float16", seed=T)
    be = get_backend("mlx")
    ids, wts = be.moe_route(x, top_k=K, score="sigmoid", norm=True, scale=scale, router=w, bias=bias, n_routers=2)
    rid, rw = RS.rowsel_multi(x, w, bias, scale, 2, K, True)
    mx.eval(ids, wts, rid, rw)
    assert np.array_equal(np.array(ids), np.array(rid)) and np.array_equal(np.array(wts), np.array(rw))


@pytest.mark.parametrize("T", [9, 16, 32, 40, 64])
@pytest.mark.parametrize("score", ["softmax", "sigmoid", "sigmoid_stable", "sigmoid_logit"])
@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
def test_single_router_rows(T, score, dt):
    x, w, bias, _ = _case(T, 1, dt, seed=T)
    be = get_backend("mlx")

    def route(v):
        return be.moe_route(v, top_k=K, score=score, norm=True, scale=1.5, router=w, bias=bias, eps=1e-20)
    ids, wts = route(x)
    mx.eval(ids, wts)
    lg = _np(x) @ _np(w).T
    if score == "softmax":
        z = np.exp(lg - lg.max(-1, keepdims=True))
        sc = z / z.sum(-1, keepdims=True)
    else:
        sc = 1.0 / (1.0 + np.exp(-lg))
    pick = (lg if score == "sigmoid_logit" else sc) + _np(bias)
    _check(ids, wts, sc, pick, np.full(E, 1.5), (lambda t: np.maximum(t, 1e-20)) if score == "sigmoid_stable" else (lambda t: t + 1e-20))
    a_ids, a_wts = _alone(route, x)
    assert np.array_equal(np.array(ids).reshape(a_ids.shape), a_ids) and np.array_equal(np.array(wts).reshape(a_wts.shape), a_wts)
