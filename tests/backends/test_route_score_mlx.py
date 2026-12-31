"""MLX moe_route score dispatch (backends/route_score.py rule): unknown score raises naming it; the 4 known names match the numpy reference
tests/backends/ds41_ref.py on the same seeded inputs the torch test uses (torch == MLX through it). Runs on mx.cpu."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import ds41_ref as R  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402

KNOWN = ("softmax", "sigmoid", "sigmoid_stable", "sqrtsoftplus")


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _route(score, seed=1, bias=True, eps=1e-20):
    x, w, b = R.inputs_route(seed)
    me = object.__new__(MLXBackend)
    sel, wt = me._moe_route(mx.array(x), top_k=6, score=score, norm=True, scale=2.5, router=mx.array(w), bias=mx.array(b) if bias else None, eps=eps)
    return (x, w, b if bias else None), R.canon(np.array(sel), np.array(wt.astype(mx.float32)))


def test_unknown_score_raises():
    with pytest.raises(ValueError, match="'gelu_router'"):
        _route("gelu_router", bias=False)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("score", KNOWN)
def test_known_scores_match_reference(score, bias):
    (x, w, b), (gs, gw) = _route(score, bias=bias)
    rs, rw = R.route(x, w, b, 6, score, True, 2.5)
    np.testing.assert_array_equal(gs, rs)
    np.testing.assert_allclose(gw, rw, rtol=1e-5, atol=1e-6)
