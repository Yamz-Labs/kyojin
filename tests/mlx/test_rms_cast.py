# SPDX-License-Identifier: MIT
"""Verify rms_cast.rms_norm_cast matches mx.fast.rms_norm(x fp16, w bf16/fp32).astype(fp16) within <= 1 fp16 ULP."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if mx.default_device() != mx.gpu:
    pytest.skip("needs the Metal GPU", allow_module_level=True)
from kyojin_core.ext.mlx import rms_cast  # noqa: E402


@pytest.fixture(autouse=True)
def _use_gpu():
    mx.set_default_device(mx.gpu)


@pytest.mark.parametrize("d", [7, 100, 512, 1000, 1536, 2304, 4096, 5120])
@pytest.mark.parametrize("rows", [1, 3, 16])
@pytest.mark.parametrize("wdt", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("scale", [1e-2, 1.0, 40.0])
def test_matches_stock_within_1ulp(d, rows, wdt, scale):
    rng = np.random.default_rng(d * 31 + rows)
    x = mx.array((rng.standard_normal((rows, d)) * scale).astype(np.float16))
    w = mx.array(rng.standard_normal(d).astype(np.float32)).astype(wdt)
    for eps in (1e-6, 1e-5):
        ref = mx.fast.rms_norm(x, w, eps).astype(mx.float16)
        got = rms_cast.rms_norm_cast(x, w, eps)
        mx.eval(ref, got)
        assert got.dtype == mx.float16 and got.shape == ref.shape
        r_u = np.array(ref.view(mx.uint16), dtype=np.int32)
        g_u = np.array(got.view(mx.uint16), dtype=np.int32)
        # Convert IEEE-754 sign-magnitude uint16 to monotonic signed int for exact ULP distance
        r_ord = np.where(r_u & 0x8000, -(r_u & 0x7FFF), r_u)
        g_ord = np.where(g_u & 0x8000, -(g_u & 0x7FFF), g_u)
        assert int(np.abs(r_ord - g_ord).max()) <= 1


def test_usable():
    x = mx.zeros((1, 5120), dtype=mx.float16)
    assert rms_cast.usable(x, mx.zeros((5120,), dtype=mx.bfloat16))
    assert rms_cast.usable(x, mx.zeros((5120,), dtype=mx.float32))
    assert not rms_cast.usable(x, mx.zeros((5120,), dtype=mx.float16))
    assert not rms_cast.usable(x.astype(mx.float32), mx.zeros((5120,), dtype=mx.bfloat16))
