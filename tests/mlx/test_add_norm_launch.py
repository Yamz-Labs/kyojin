# SPDX-License-Identifier: MIT
"""h = x + r (or x + rms_norm(r) * v) and rms_norm(h) * w in one launch (portable_add_rmsnorm_held_core): the bits of the add and of MLX's norms run apart."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal kernel")

from kyojin_core.ext.mlx import gpu_port_glue as G  # noqa: E402


@pytest.fixture(autouse=True)
def _gpu():
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev)


def _apart(x, r, norms):
    for v, e in norms[:-1]:
        r = mx.fast.rms_norm(r, v, e)
    h = x.astype(mx.float32) + r.astype(mx.float32)
    h = (mx.clip(h, -65504, 65504) if x.dtype == mx.float16 else h).astype(x.dtype)
    return h, mx.fast.rms_norm(h, *norms[-1])


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("two", [False, True])
@pytest.mark.parametrize("R, D", [(1, 2048), (1, 3072), (1, 6656), (2, 12288), (8, 5120), (3, 1000), (5, 44), (2, 4100), (2, 30)])
def test_same_bits_as_the_add_and_the_norms_apart(dt, two, R, D):
    rng = np.random.default_rng(D + R)
    n = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))
    x, r, v, w = (n(R, D) * 3).astype(dt), n(R, D).astype(dt), (n(D) * 0.1 + 1).astype(dt), (n(D) * 0.1 + 1).astype(dt)
    want = _apart(x, r, ((v, 1e-5), (w, 1e-6)) if two else ((w, 1e-6),))
    for _ in range(5):                                                          # the two sums must not share their slots: such a race shows now and then
        got = G.norm_add_rmsnorm(x, r, v, w, 1e-5, 1e-6) if two else G.add_rmsnorm(x, r, w, 1e-6)
        assert all(a.dtype == dt and mx.array_equal(a, b).item() for a, b in zip(got, want))


def test_the_add_saturates_on_fp16():
    x = mx.full((1, 64), 60000.0, mx.float16)
    h, y = G.add_rmsnorm(x, x, mx.ones((64,), mx.float16), 1e-6)
    assert (h == 65504).all().item() and mx.isfinite(y).all().item()
