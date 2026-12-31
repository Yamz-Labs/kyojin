import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import gemv_rows32 as GD  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("R", [1, 2, 5, 8])
def test_dual_matches_fp32(dt, R):
    mx.random.seed(R)
    w0 = (mx.random.normal((96, 256)) * 0.1).astype(dt)
    w1 = (mx.random.normal((96, 256)) * 0.1).astype(dt)
    x = mx.random.normal((R, 256))
    assert GD.supported(x, w0, w1)
    a, b = GD.gemv_dual(x, w0, w1)
    ra = np.array(x, dtype=np.float64) @ np.array(w0.astype(mx.float32), dtype=np.float64).T
    rb = np.array(x, dtype=np.float64) @ np.array(w1.astype(mx.float32), dtype=np.float64).T
    assert np.abs(np.array(a) - ra).max() < 1e-4 * np.abs(ra).max()
    assert np.abs(np.array(b) - rb).max() < 1e-4 * np.abs(rb).max()


def test_row_invariant():
    w0 = mx.random.normal((64, 128)).astype(mx.bfloat16)
    w1 = mx.random.normal((64, 128)).astype(mx.bfloat16)
    x = mx.random.normal((5, 128))
    a, _ = GD.gemv_dual(x, w0, w1)
    for r in range(5):
        s, _ = GD.gemv_dual(x[r:r + 1], w0, w1)
        assert np.array_equal(np.array(a[r]), np.array(s[0]))
