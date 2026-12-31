import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import gemv16 as G  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


def _ref(x, w):
    return np.array(x.astype(mx.float32), dtype=np.float64) @ np.array(w.astype(mx.float32), dtype=np.float64).T


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("N,K", [(384, 2304), (1001, 520), (130, 4096)])
@pytest.mark.parametrize("tpg,rt", [(512, 1), (128, 2), (32, 1)])
def test_gemv16_matches_fp64_and_is_row_invariant(dt, N, K, tpg, rt):
    mx.random.seed(N + K)
    w = (mx.random.normal((N, K)) * 0.05).astype(dt)
    x = (mx.random.normal((8, K)) * 0.5).astype(dt)
    ref = _ref(x, w)
    tol = (2e-3 if dt == mx.float16 else 1.6e-2) * np.abs(ref).max()          # one rounding of the 16-bit output (fp32 accumulate)
    full = G.gemv(x, w, tpg, rt)
    assert full.dtype == dt and full.shape == (8, N)
    assert np.abs(np.array(full.astype(mx.float32)) - ref).max() < tol
    for R in (1, 2, 5):                                                       # a row's value does not depend on how many rows ride along
        assert mx.array_equal(G.gemv(x[:R], w, tpg, rt), full[:R]).item()


def test_gemv16_routing_rule():
    x = mx.zeros((1, 2304), dtype=mx.float16)
    assert G.use(x, mx.zeros((384, 2304), dtype=mx.float16))
    assert not G.use(x, mx.zeros((48, 2304), dtype=mx.float16))              # N < 128: stock
    assert not G.use(mx.zeros((1, 4096), dtype=mx.float16), mx.zeros((5376, 4096), dtype=mx.float16))   # 42 MiB > 40 MiB: stock
    assert not G.use(x.astype(mx.float32), mx.zeros((384, 2304), dtype=mx.float16))                    # dtype mismatch: stock
    assert not G.use(mx.zeros((9, 2304), dtype=mx.float16), mx.zeros((384, 2304), dtype=mx.float16))  # > 8 rows: stock


def test_backend_dense_linear_routes_and_matches_stock():
    from kyojin_core.backend import get_backend
    B = get_backend("mlx")
    mx.random.seed(3)
    w = (mx.random.normal((768, 2304)) * 0.05).astype(mx.float16)
    for R in (1, 4):
        x = (mx.random.normal((R, 2304)) * 0.5).astype(mx.float16)
        y = B._linear_single(x, w)                                            # type: ignore[attr-defined]
        stock = x @ w.T
        if R == 1:
            assert mx.array_equal(y, G.gemv(x, w)).item()   # the 1-row dense dispatch took the split-K GEMV
            assert np.abs(np.array(y.astype(mx.float32)) - np.array(stock.astype(mx.float32))).max() < 2e-3 * float(mx.abs(stock).max())
        else:
            assert mx.array_equal(y, stock).item()                            # verify rows: stock (outside solo mode)
