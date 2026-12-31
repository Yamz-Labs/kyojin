"""Per-expert MXFP4 tensors -> one stack (graph/packed_experts.mxfp4_stack): the two layouts, the scale range of the pointer kernels, any array library."""
import numpy as np
import pytest

from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.packed_experts import mxfp4_bytes, mxfp4_stack


def _layer(K, lo=110, hi=125, E=2, N=3):
    g = np.random.default_rng(0)
    return ([g.integers(0, 256, (N, K // 2), dtype=np.uint8) for _ in range(E)], [g.integers(lo, hi, (N, K // 32), dtype=np.uint8) for _ in range(E)])


@pytest.fixture(params=["torch", "mlx"])
def ops(request):
    pytest.importorskip({"torch": "torch", "mlx": "mlx.core"}[request.param])
    return get_ops(request.param)


def _np(o, a):
    return np.asarray(o.to_numpy(a))


def test_joined_rows_layout():
    w, s = _layer(128)
    q, c, rows = mxfp4_bytes(w, s, joined=True)
    assert rows.shape == (2, 3, 128 // 2 + 128 // 32)
    assert np.array_equal(rows[..., :64], np.stack(w)) and np.array_equal(rows[..., 64:], np.stack(s))
    assert np.shares_memory(q, rows) and np.shares_memory(c, rows)


def test_plain_stack_keeps_the_stored_bytes(ops):
    w, s = _layer(64, lo=40)
    st = mxfp4_stack(ops, w, s, word="<u1")
    assert st.shape == (2, 3, 64) and st.row_ptrs is None
    assert np.array_equal(_np(ops, st.q), np.stack(w)) and np.array_equal(_np(ops, st.scales), np.stack(s))


@pytest.mark.parametrize("K,lo,hi,joined,ptrs", [(128, 110, 125, True, True), (128, 60, 125, True, True), (128, 120, 140, True, False), (64, 110, 125, False, False)])
def test_pointer_rows(ops, K, lo, hi, joined, ptrs):
    """scales under the kernel's range are raised to its floor, scales over it keep the stack off the pointer kernels; K % 128: no joined rows"""
    w, s = _layer(K, lo, hi)
    s[0][0, 0] = hi - 1
    seen = []
    st = mxfp4_stack(ops, w, s, addresses=lambda rows: seen.append(tuple(rows.shape)) or "ptrs")
    assert (st.row_ptrs == "ptrs") == ptrs and seen == ([(2, 3, K // 2 + K // 32)] if ptrs else [])
    assert np.array_equal(_np(ops, st.q), np.stack(w))
    assert np.array_equal(_np(ops, st.scales), np.maximum(np.stack(s), 99) if joined else np.stack(s))
