# SPDX-License-Identifier: MIT
"""weights/fake_quant: the torch primitives give the MLX result bit for bit (stock ops and the fp8 Metal kernel)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_act_fakequant as M  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.weights import fake_quant as FQ  # noqa: E402


@pytest.mark.parametrize("name,block", [("fp8_ue8m0", 32), ("fp4_ue8m0", 32), ("fp4_e4m3", 16)])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_torch_equals_mlx(name, block, dtype):
    r = np.random.default_rng(0)
    x = (r.standard_normal((2000, 64)) * np.exp(r.uniform(-8, 6, (2000, 1)))).astype(dtype)
    x[0] = 0
    want = getattr(FQ, name)(get_ops("torch"), torch.from_numpy(x), block).numpy()
    if name == "fp8_ue8m0":
        np.testing.assert_array_equal(np.array(M.fake_quant_fp8_ue8m0(mx.array(x), block)), want)
    np.testing.assert_array_equal(np.array(FQ.__dict__[name](get_ops("mlx"), mx.array(x), block)), want)
