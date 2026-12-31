"""Foreign linears take fp16 rows: values out of the fp16 range saturate, whatever the input dtype."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx.foreign_linear import sat16  # noqa: E402


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float32])
def test_sat16_saturates_instead_of_inf(dt):
    y = sat16(mx.array([1e6, -1e6, 65280.0, 1.5]).astype(dt))
    assert y.dtype == mx.float16
    assert y.tolist() == [65504.0, -65504.0, 65280.0, 1.5]
