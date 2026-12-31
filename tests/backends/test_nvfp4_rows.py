"""The packed NVFP4 row table gives the rows of the dense decode, bit for bit, and is what `embed_table` binds for an NVFP4 vocabulary table."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_weights_backend as TW  # noqa: E402
from kyojin_core.weights.nvfp4 import chunks  # noqa: E402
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


def test_packed_rows_are_the_dense_rows():
    t = _table()
    dense = torch.cat([torch.from_numpy(np.array(v)) for _, v in chunks(t, 128)]).to(torch.bfloat16)
    rows = TW.embed_table(t, "cpu")
    assert isinstance(rows, TW.NvfpRows) and rows.shape == (300, 64)
    ids = torch.tensor([[0, 299, 7], [7, 1, 128]])
    got = rows[ids]
    assert got.dtype == torch.bfloat16 and got.shape == (2, 3, 64)
    assert torch.equal(got.view(torch.int16), dense[ids].view(torch.int16))
