"""Prompt-chunk glue fusion: sigmoid_gate and the residual add + stream cast run as ONE compiled elementwise kernel above 1M
elements; every dtype pair must be bit-identical to the eager chain (and the eager chain stays in place for decode-size rows). Metal only."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_hc_moe_ops as H  # noqa: E402
from kyojin_core.backend import get_backend  # noqa: E402
import kyojin_core.backends.mlx  # noqa: E402,F401

ROWS, COLS = 520, 2048           # 1.06M elements >= PF_ELEMS


def _gpu():
    mx.set_default_device(mx.gpu)       # tests/mlx/conftest.py defaults to mx.cpu and restores after each test


def _rand(dt, rows=ROWS, scale=4.0):
    return (mx.random.normal((rows, COLS)) * scale).astype(dt)


@pytest.mark.parametrize("dx,dg", [(mx.float16, mx.float16), (mx.float32, mx.float16), (mx.float32, mx.float32), (mx.bfloat16, mx.bfloat16)])
@pytest.mark.parametrize("rs", [False, True])
def test_sigmoid_gate_fused_bitwise(dx, dg, rs):
    _gpu()
    if rs and dx != dg:
        pytest.skip("round_sigmoid is used with x and g in one dtype")
    x, g = _rand(dx), _rand(dg)
    got, ref = H.sigmoid_gate(x, g, rs), H._sg_eager(x, g, rs)
    assert got.dtype == ref.dtype
    assert bool(mx.array_equal(got, ref).item())
    assert len(H._SG_FUSED) >= 1          # the compiled path ran (not the eager fallthrough)


def test_sigmoid_gate_small_rows_stay_eager():
    _gpu()
    n = len(H._SG_FUSED)
    x, g = _rand(mx.float16, rows=4), _rand(mx.float16, rows=4)
    assert bool(mx.array_equal(H.sigmoid_gate(x, g, False), H._sg_eager(x, g, False)).item())
    assert len(H._SG_FUSED) == n


@pytest.mark.parametrize("da,db", [(mx.float16, mx.float32), (mx.float16, mx.float16), (mx.float32, mx.float32), (mx.float32, mx.float16), (mx.bfloat16, mx.bfloat16),
                                   (mx.bfloat16, mx.float16), (mx.float16, mx.bfloat16), (mx.float32, mx.bfloat16), (mx.bfloat16, mx.float32)])
def test_add_stream_cast_fused_bitwise(da, db, monkeypatch):
    _gpu()
    be = get_backend("mlx")
    monkeypatch.setitem(be.__dict__, "_stream", mx.float16)
    a, b = _rand(da), _rand(db)
    y = a + b                                                            # the eager chain: add, then the stream cast
    ref = y if y.dtype == mx.float16 else y.astype(mx.float16)
    got = be.add(a, b)
    assert got.dtype == ref.dtype
    assert bool(mx.array_equal(got, ref).item())
    assert mx.float16 in be.__dict__["_add_fused"]
