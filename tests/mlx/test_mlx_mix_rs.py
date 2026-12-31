"""flag mix_rs: the prompt mHC mixes with the row scales summed inside the NAX GEMM kernel equal the fp64 reference to fp32 rounding
of the sum of squares, for both eps modes and a partial last 32-row tile."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal", allow_module_level=True)

from kyojin_core.ext.mlx import mhc_prefill as MP  # noqa: E402

if not MP.available():
    pytest.skip("no neural accelerators", allow_module_level=True)


@pytest.mark.parametrize("eps_mode", ["inside", "outside_sqrt"])
def test_fused_row_scales_equal_the_fp64_mixes(eps_mode):
    T, D = 100, 512                                                         # 4 tiles of 32 rows, the last one partial; K = 2048 = 8 x 4 x 64
    r = np.random.default_rng(3)
    x = mx.array((r.standard_normal((1, T, 4, D)) * np.linspace(0.1, 3.0, T)[None, :, None, None]).astype(np.float16))   # row norms spread 30x
    fn = mx.array((r.standard_normal((24, 4 * D)) * 0.02).astype(np.float32))
    got = np.array(MP.mixes(x, fn, 1e-6, eps_mode=eps_mode))
    assert got.shape == (1, T, 24)
    xf = np.array(x.astype(mx.float32)).reshape(T, -1).astype(np.float64)
    m = (xf ** 2).mean(1)
    rs = 1 / np.sqrt(m + 1e-6) if eps_mode == "inside" else 1 / (np.sqrt(m) + 1e-6)
    want = (xf @ np.array(fn).astype(np.float64).T) * rs[:, None]             # fp64 reference: rms_norm(x) @ fn.T
    np.testing.assert_allclose(got[0], want, rtol=1e-4, atol=1e-5 * np.abs(want).max())
