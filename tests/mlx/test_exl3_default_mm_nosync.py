"""RowExperts.lin hands the device slices of suh / svh to Mul1Gemv (no np.array host round trip): same bits as the numpy-fed kernel (GPU, random tensors)."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu or not mx.metal.is_available(), reason="needs the Metal kernels")

from kyojin_core.backends import mlx_exl3 as X  # noqa: E402


def test_default_mm_device_slices_bit_exact():
    kt, nt, K, E = 8, 8, 3, 3                                   # 128 x 128 linear, 3 bpw
    rng = np.random.default_rng(0)
    words = mx.array(rng.integers(0, 2**32, size=(E * kt * nt * 16 * K // 2,), dtype=np.uint32))
    suh = mx.array(rng.choice([-1.0, 1.0], size=(E, kt * 16)).astype(np.float16))
    svh = mx.array(rng.choice([-1.0, 1.0], size=(E, nt * 16)).astype(np.float16))
    n = kt * nt * 16 * K // 2
    st = types.SimpleNamespace(cb="mul1", suh=suh, svh=svh, expert_trellis=lambda e: words[e * n:(e + 1) * n].view(mx.int16).reshape(kt, nt, 16 * K))
    ex = X.Exl3MlxExperts({"w1": {}, "w3": {}, "w2": {}}, 4.0, 0.0)
    ex.stacks = {"gate": st}
    from kyojin_core.backends.mlx import _km
    x = mx.array(rng.standard_normal((1, kt * 16)).astype(np.float16))
    for e in range(E):
        ref = _km("kernels").Mul1Gemv(st.expert_trellis(e), np.array(suh[e]), np.array(svh[e]), rows=1, out_dtype=mx.float32, cb="mul1")(x)
        got = ex.lin("gate", e)(x)
        assert float(mx.max(mx.abs(got - ref))) == 0.0
