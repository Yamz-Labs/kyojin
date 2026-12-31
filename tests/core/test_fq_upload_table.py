"""_upload_dense: one table kind -> uploader; slab shapes pinned for every dense format."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import foreign_quant_kernels as FQ


class _W:
    def __init__(self, fmt, shape, raw=None, parts=None):
        self.fmt, self.shape, self._raw, self.parts = fmt, shape, raw, parts

    def view(self):
        return self._raw


class _P:
    def __init__(self, a):
        self.a = a

    def view(self):
        return self.a


def _up(w):
    return FQ._upload_dense(type("O", (), {})(), w, torch.device("cpu"))


@pytest.mark.parametrize("fmt,K,bb,grp,shape3", [("q8_0", 64, 34, 32, True), ("iq2_xxs", 512, 66, 256, True)])
def test_slab_formats(fmt, K, bb, grp, shape3):
    raw = np.arange(3 * (K // grp) * bb, dtype=np.uint8)
    e = _up(_W(fmt, (3, K), raw))
    assert tuple(e.qs.shape) == (3, K // grp, bb) and e.meta is None and e.gs == 1.0
    assert e.qs.reshape(-1).numpy().tolist() == raw.tolist()


def test_kq_flat_and_nvfp4():
    fmt = "q4_k"
    grp, bb = FQ.KQ_BLOCK_GROUP[fmt], FQ.KQ_BLOCK_BYTES[fmt]
    raw = np.arange(2 * bb, dtype=np.uint8)
    e = _up(_W(fmt, (2, grp), raw))
    assert tuple(e.qs.shape) == (2, bb)
    N, K = 2, 64
    parts = {"weight": _P(np.arange(N * K // 2, dtype=np.uint8)), "scale": _P(np.arange(N * K // 16, dtype=np.uint8)),
             "global_scale": _P(np.array([2.5], dtype=np.float32))}
    e = _up(_W("nvfp4", (N, K), parts=parts))
    assert tuple(e.qs.shape) == (N, K // 2) and tuple(e.meta.shape) == (N, K // 16) and e.gs == 2.5
    assert FQ._is_fq_tensor(_W("nvfp4", (N, K), parts=parts)) and not FQ._is_fq_tensor(_W("nvfp4", (N, K), parts={"weight": 1}))
