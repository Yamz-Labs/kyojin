"""fuse.mixvec (the mHC mix vector in one launch) against the stock rms_norm + matmul."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)

from kyojin_core.ext.mlx import fuse as F  # noqa: E402


@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
def test_mixvec_matches_stock(dt):
    rng = np.random.default_rng(0)
    x = mx.array(rng.standard_normal((3, 20480)).astype(np.float32)).astype(getattr(mx, dt))
    fn = mx.array(rng.standard_normal((8, 20480)).astype(np.float32))
    got = F.mixvec(x, fn, 1e-6)
    ref = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6) @ fn.T
    np.testing.assert_allclose(np.array(got), np.array(ref), rtol=1e-3, atol=1e-4)
    assert F.mixvec(x[:, :2048], fn[:, :2048], 1e-6) is None          # fewer than 4096 elements: the caller keeps the stock ops
