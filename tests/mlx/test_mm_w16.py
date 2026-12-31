import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_hc_moe_ops import mm_w16  # noqa: E402


def _ref(x, w):
    return np.asarray(x, np.float64) @ np.asarray(w.astype(mx.float32), np.float64).T


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 3, 8])
def test_cast_product(dt, rows):
    rng = np.random.default_rng(rows)
    x = mx.array(rng.standard_normal((rows, 512)).astype(np.float32))
    w = mx.array(rng.standard_normal((96, 512)).astype(np.float32)).astype(dt)
    y = mm_w16(x, w)
    assert y.dtype == mx.float32 and y.shape == (rows, 96)
    want = np.asarray((x.astype(dt) @ w.T).astype(mx.float32))
    assert np.array_equal(np.asarray(y), want)
    assert np.abs(np.asarray(y) - _ref(np.asarray(x), w)).max() < 0.5      # within 16-bit output rounding of the exact product


def test_off_paths(monkeypatch):
    w = mx.ones((8, 64), mx.bfloat16)
    xb = mx.ones((2, 64), mx.bfloat16)
    assert mm_w16(xb, w).dtype == mx.bfloat16                  # not fp32: plain product
    big = mx.ones((9, 64), mx.float32)
    assert np.allclose(np.asarray(mm_w16(big, w)), 64.0)       # > 8 rows: plain product
