"""One launch rounds a row to fp4, codes it and gives its block scales: the bits of the array chains."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import fp4_blocks as F, fp4pack as P  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.weights import fake_quant as FQ  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def rows(dt, n=4096, D=512):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, n, D)) * np.exp2(rng.uniform(-14, 9, (1, n, D // 16))).repeat(16, -1)
    x[0, 0], x[0, 1, ::3], x[0, 2, :40] = 0.0, -0.0, 6e-8
    grid = rng.choice([0.25, 0.5, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], (n // 2, D)) * rng.choice([-1, 1], (n // 2, D))
    x[0, n // 2:] = grid * np.exp2(rng.integers(-9, 6, (n // 2, 1)))                     # the ties
    return mx.array(x.astype(np.float32)).astype(dt)


@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("block,e4m3", [(16, True), (32, False)])
def test_the_launch_gives_the_bits_of_the_chains(dt, block, e4m3):
    x = rows(getattr(mx, dt))
    y, codes, scales = F.fp4_rows(x, block, e4m3)
    ref = (FQ.fp4_e4m3 if e4m3 else FQ.fp4_ue8m0)(get_ops("mlx"), x)
    assert int((y != ref).sum()) == 0
    assert int((P.unpack(codes, scales, block, e4m3, x.dtype) != y).sum()) == 0
    c, s = P._pack(y, block, e4m3)                                  # what a cache packs (a subnormal e4m3 scale does not come back: the chain says so too)
    got = P.round_trip(y, block, e4m3)
    assert mx.array_equal(got[0], c) and mx.array_equal(got[1], s) and mx.array_equal(got[2], P.unpack(c, s, block, e4m3, x.dtype))
    assert mx.array_equal((got[2] == y).all(-1), (P.unpack(c, s, block, e4m3, x.dtype) == y).all(-1))


def test_off_grid_rows_do_not_round_trip_and_the_cpu_keeps_the_chain():
    x = rows(mx.float16, 8)
    assert not bool((P.round_trip(x, 16, True)[2] == x).all())
    gpu = P.round_trip(x, 16, True)
    mx.eval(gpu)
    mx.set_default_device(mx.cpu)
    assert F.fp4_rows(x, 16, True) is None and all(mx.array_equal(a, b) for a, b in zip(P.round_trip(x, 16, True), gpu))
