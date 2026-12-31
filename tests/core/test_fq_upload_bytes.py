"""foreign_quant_kernels._host_bytes: the pread path (tensor with a file location) returns the same bytes as the mmap view."""
import numpy as np

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
from kyojin_core.backends.foreign_quant_kernels import _host_bytes
from kyojin_core.weights.tensor import Tensor


def _slab(tmp_path, with_loc):
    rng = np.random.default_rng(0)
    head = rng.integers(0, 256, 4096 + 37, dtype=np.uint8)
    body = rng.integers(0, 256, 3 * 5 * 144, dtype=np.uint8)
    p = tmp_path / "pack.bin"
    p.write_bytes(head.tobytes() + body.tobytes())
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    off = head.size
    view = lambda: mm[off:off + body.size].reshape(3, 5, 144)
    t = Tensor("blk.1.ffn_gate_exps", "blk.1.ffn_gate_exps", "q4_k", (3, 5, 256), body.size, view,
               loc=(str(p), off) if with_loc else None)
    return t, body


def test_host_bytes_pread_matches_view(tmp_path):
    t, body = _slab(tmp_path, True)
    got = _host_bytes(t)
    assert got.dtype == np.uint8 and got.size == body.size
    assert np.array_equal(got, body)


def test_host_bytes_without_loc_uses_view(tmp_path):
    t, body = _slab(tmp_path, False)
    assert np.array_equal(_host_bytes(t).reshape(-1), body)

