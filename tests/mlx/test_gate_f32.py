"""fuse_router.gate_f32: the fp32 copy of a non-fp32 router weight is made once per array, not per prompt chunk (CPU only)."""
import pytest

mx = pytest.importorskip("mlx.core")


def test_gate_f32_converted_once():
    from kyojin_core.ext.mlx import fuse_router as FR
    with mx.stream(mx.cpu):
        w = mx.random.normal((8, 16)).astype(mx.bfloat16)
        a = FR.gate_f32(w)
        assert a.dtype == mx.float32 and FR.gate_f32(w) is a
        w2 = mx.random.normal((8, 16)).astype(mx.bfloat16)
        assert FR.gate_f32(w2) is not a
        f = mx.zeros((8, 16), dtype=mx.float32)
        assert FR.gate_f32(f) is f
