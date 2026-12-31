"""MLX: the packed NVFP4 row table gives the rows of the dense decode, bit for bit, in bf16 and in the fp16 of set_dense_dtype, also inside mx.compile."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_pack_backend import KIT  # noqa: E402
from kyojin_core.weights.tensor import Tensor  # noqa: E402


class _Part:
    def __init__(self, a):
        self.a = a

    def view(self):
        return self.a


def _table(n=300, k=64):
    rng = np.random.default_rng(0)
    w = rng.integers(0, 256, (n, k // 2), np.uint8)
    w[0] = np.arange(k // 2) * 8                                       # every code, -0.0 included
    s = rng.integers(0, 0x7F, (n, k // 16), np.uint8) | (rng.integers(0, 2, (n, k // 16), np.uint8) << 7)
    g = np.array([0.0137], np.float32)
    parts = {"weight": _Part(w), "scale": _Part(s), "weight_scale_2": _Part(g.view(np.uint8))}
    return Tensor("embed", "embed.weight", "nvfp4", (n, k), w.nbytes + s.nbytes + 4, None, parts=parts, meta={"group_size": 16})


def _bits(x):
    return np.array(x.view(mx.uint16))


@pytest.mark.parametrize("narrow", [False, True])
def test_packed_rows_are_the_dense_rows(narrow):
    t = _table()
    dense = KIT.nvfp4_dense(t, "bfloat16")
    rows = KIT.NvfpRows(t, None)
    if narrow:
        dense = dense.astype(mx.float16)
        rows.narrow(mx.float16)
    ids = mx.array([[0, 299, 7], [7, 1, 128]])
    want = mx.take(dense, ids, axis=0)
    for got in (rows[ids], mx.compile(lambda i: rows[i])(ids)):
        assert got.dtype == dense.dtype and got.shape == (2, 3, 64)
        assert np.array_equal(_bits(got), _bits(want))
