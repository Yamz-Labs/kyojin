"""MLX moe_route, sqrt(softplus) + bias router (DS4.1 style) on decode / verify rows: the backend runs rowdot + router_select (fuse_router.route_ref);
ids and weights must be bit-identical to that reference and match the plain mx-ops sequence (sqrt(softplus(x @ W.T)), biased top-k, renorm, scale)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)

from kyojin_core.backend import get_backend  # noqa: E402
from kyojin_core.ext.mlx import fuse_router as FR  # noqa: E402


def _case(R, H=1024, E=128, seed=0, wdt=None):
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal((R, H)).astype(np.float32)).astype(mx.float16)
    w = mx.array((rng.standard_normal((E, H)) * 0.05).astype(np.float32))
    if wdt is not None:
        w = w.astype(wdt)
    bias = mx.array((rng.standard_normal(E) * 0.1).astype(np.float32))
    return x, w, bias


@pytest.mark.parametrize("R", [1, 2, 4, 8])
@pytest.mark.parametrize("wdt", [None, "bf16"])
def test_decode_route_is_rowdot_select_bits(R, wdt):
    x, w, bias = _case(R, seed=R, wdt=mx.bfloat16 if wdt else None)
    be = get_backend("mlx")
    ids, wts = be.moe_route(x, top_k=6, score="sqrtsoftplus", norm=True, scale=1.5, router=w, bias=bias)
    rid, rw = FR.route_ref(x, w, bias, 6, True, 1.5)
    mx.eval(ids, wts, rid, rw)
    assert np.array_equal(np.array(ids), np.array(rid)) and np.array_equal(np.array(wts), np.array(rw))
    lg = x.astype(mx.float32) @ w.astype(mx.float32).T
    sc = np.sqrt(np.logaddexp(0.0, np.array(lg, dtype=np.float64)))
    sel = np.argsort(-(sc + np.array(bias, dtype=np.float64)), axis=-1, kind="stable")[:, :6]
    ws = np.take_along_axis(sc, sel, -1)
    ws = ws / ws.sum(-1, keepdims=True) * 1.5
    assert np.array_equal(np.sort(np.array(ids), -1), np.sort(sel, -1))
    np.testing.assert_allclose(np.take_along_axis(np.array(wts), np.argsort(np.array(ids), -1), -1),
                               np.take_along_axis(ws, np.argsort(sel, -1), -1), rtol=2e-4)


def test_no_fused_route_left():
    assert not hasattr(FR, "route") and not hasattr(FR, "route_ok")
