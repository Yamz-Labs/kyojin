"""KvRewind over a real pooled-block (QSA) state on every array library: buffers written in place (torch) and arrays that are rebound (MLX, numpy) go back
to a snapshotted length or to a block boundary, and the rows committed after that give the state of a sequence that never went further."""
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.graph import qsa_block as QB
from kyojin_core.spec.heads.head_prefix import KvRewind

R, D, HD, NH = 4, 6, 4, 2
RNG = np.random.default_rng(5)
QK = RNG.standard_normal(((NH + 1) * HD, D)).astype(np.float32)
X = RNG.standard_normal((40, D)).astype(np.float32)


def _numpy():
    from tests.graph.test_hc_qsa_ple_blocks import OPS
    return OPS, lambda a: a


def _mlx():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_hc_qsa_ple import _OPS
    return _OPS, mx.array


def _torch():
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    return TorchRef("cpu"), torch.from_numpy


class Head(KvRewind):
    TOKEN_SHIFT = 1

    def __init__(self, lib):
        self.lib, (self.ops, self.arr) = lib, {"numpy": _numpy, "mlx": _mlx, "torch": _torch}[lib]()
        self.st, self.mv, self.ids = {}, 0, list(range(100))
        self.kw = dict(n_head=NH, head_dim=HD, budget=400, compress_ratio=R, rope_dim=2, rope_base=1e4, eps=1e-6, qk=self.arr(QK),
                       q_norm=self.arr(np.zeros((NH, HD), np.float32)), k_norm=self.arr(np.zeros(HD, np.float32)))

    def _mtp_state(self):
        return {"qsa": self.st}

    def _set_committed(self, n):
        self.mv = n

    def commit(self, upto):
        x, pos = self.arr(X[self.mv:upto]), self.arr(np.arange(self.mv, upto))
        if self.lib == "torch":
            self.ops.qsa_indexer(x, pos, state=self.st, **self.kw)
        else:
            be = SimpleNamespace(linear=lambda v, weight: v @ weight.T)
            QB.qsa_indexer(be, self.ops, x, pos, state=self.st, **self.kw)
        self.mv = upto

    def live(self):
        """the rows a later step can read"""
        return int(self.st["n"]), np.array(self.st["blk_k"])[:self.mv // R], np.array(self.st["tail_k"])[:self.mv % R]


def _same(a, b):
    assert a[0] == b[0]
    np.testing.assert_allclose(a[1], b[1], rtol=1e-6)
    np.testing.assert_allclose(a[2], b[2], rtol=1e-6)


@pytest.mark.parametrize("lib", ["numpy", "mlx", "torch"])
def test_back_to_the_snapshot_and_on(lib):
    h, ref = Head(lib), Head(lib)
    h.commit(14)
    h._snap_head(14)
    h.commit(27)
    ids = h.ids[:15] + [-1]
    assert h._kv_why(ids, 15, 14) is None and h._kv_why([-1] + ids[1:], 15, 14) is not None
    assert h._rewind_to(ids, 15, 14, h.mv) and h.mv == 14
    ref.commit(14)
    _same(h.live(), ref.live())
    for d in (h, ref):
        d.commit(22)
    _same(h.live(), ref.live())


@pytest.mark.parametrize("lib", ["numpy", "mlx", "torch"])
def test_back_to_a_block_boundary_and_on(lib):
    h, ref = Head(lib), Head(lib)
    h.commit(27)
    assert h._block_ok(12) and h._rewind_block(12) and h.mv == 12
    for d in (h, ref):
        d.commit(15)
    _same(h.live(), ref.live())


def test_a_fixed_ring_without_a_row_count_is_refused():
    h = Head("numpy")
    h.commit(9)
    del h.st["n"]
    assert not h._block_ok(8) and h._kv_why(h.ids, 6, 5) is not None
