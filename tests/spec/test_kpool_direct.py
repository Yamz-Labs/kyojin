"""PoolRows.key_lists is bit-exact with the dense kpool_allow + the mask lists of triton_dsa_gather.TritonLists (CPU reference path)."""
import pytest

torch = pytest.importorskip("torch")

import sys
import types

_STUBBED = False
try:
    import triton  # noqa: F401
except ImportError:
    _STUBBED = True                                  # CPU box: the CPU reference path needs only the module to import
    _tr = types.ModuleType("triton")
    _tr.jit = lambda f=None, **k: (f if f is not None else (lambda g: g))
    _tl = types.ModuleType("triton.language")
    _tl.constexpr = object
    _tr.language = _tl
    sys.modules["triton"], sys.modules["triton.language"] = _tr, _tl

import numpy as np

from kyojin_core.graph.qsa_allow import PoolRows, list_width
from kyojin_core.backends.triton_dsa_gather import TritonLists
from kyojin_core.graph.ops import get_ops

if _STUBBED:                                         # never leak the stub into other test modules
    sys.modules.pop("triton", None)
    sys.modules.pop("triton.language", None)


def gather_indices(am, n):
    """(ids, cnt) of the allow mask's causal keys, through the kernel object select_prefill uses"""
    k = TritonLists(get_ops("torch"), torch.float16)
    return k.lists(k.visible(am, n, am.shape[0], am), n)


def _oracle(order, take, pos, n_tot, k, tail):
    """the allow mask, key by key: the taken blocks' visible keys + the row's own tail"""
    m, order, take = np.zeros((len(pos), n_tot), bool), order.tolist(), take.tolist()
    for t, p in enumerate(int(v) for v in pos):
        for b, on in zip(order[t], take[t]):
            if on:
                m[t, b * k:min(b * k + k, p + 1)] = True
        if tail is not None:
            m[t, (p - p % k if tail else p + 1 - (p + 1) % k):p + 1] = True
    return m


def kpool_allow(order, take, pos, n_tot, k, tail):
    return torch.from_numpy(_oracle(order.cpu(), take.cpu(), pos.cpu(), n_tot, k, tail)).to(pos.device)


def _same_lists(short, wide):
    """the same ids, then -1 only: the width past the longest list carries nothing"""
    W = short.shape[1]
    assert short.dtype == wide.dtype and wide.shape[1] >= W
    assert torch.equal(short, wide[:, :W]) and bool((wide[:, W:] == -1).all())


def direct_indices(order, take, pos, k, tail, n_tot):
    return PoolRows(order, take, pos, k, tail, n_tot).key_lists()


def _case(seed, T, n, k, C, select_tail):
    g = torch.Generator().manual_seed(seed)
    n_tot = n + T
    P = n_tot // k
    pos = n + torch.arange(T)
    gend = torch.arange(P) * k + (k - 1)
    vis = (gend[None] < pos[:, None]) if select_tail else (gend[None] <= pos[:, None])
    sc = torch.rand(T, P, generator=g).masked_fill(~vis, float("-inf"))
    n_top = min(C, P)
    order = sc.topk(n_top, dim=1).indices
    take = torch.isfinite(sc.gather(1, order))
    return order, take, pos, n_tot


@pytest.mark.parametrize("select_tail", [False, True])
@pytest.mark.parametrize("T,n,k,C", [(64, 0, 4, 16), (64, 1000, 4, 32), (96, 4093, 8, 64), (128, 777, 2, 5), (70, 5, 4, 100), (64, 8190, 16, 24)])
def test_direct_equals_dense_gather(T, n, k, C, select_tail):
    order, take, pos, n_tot = _case(T + n + k, T, n, k, C, select_tail)
    dense = kpool_allow(order, take, pos, n_tot, k, select_tail)
    idx0, cnt0 = gather_indices(dense, n)
    idx1, cnt1 = direct_indices(order, take, pos, k, select_tail, n_tot)
    assert torch.equal(cnt0, cnt1)
    _same_lists(idx0, idx1)
    assert idx1.shape[1] == list_width(order.shape[1], k, n_tot)         # from the shapes, never from the counts


def test_blockallow_dense_and_to():
    order, take, pos, n_tot = _case(3, 64, 300, 4, 20, False)
    ba = PoolRows(order, take, pos, 4, False, n_tot)
    ref = kpool_allow(order, take, pos, n_tot, 4, False)
    assert torch.equal(ba.to_dense_mask(n_tot), ref)
    assert torch.equal(ba.to_dense_mask(), ref)
    assert int(ref.sum(1).max()) <= ba.row_width() <= 20 * 4 + 4
    assert ba.to_dense_mask(n_tot + 5).shape[1] == n_tot + 5


def test_overlap_deduped():
    # a taken block that overlaps the partial-block tail must not repeat a key
    k, n, T = 4, 20, 64
    pos = n + torch.arange(T)
    n_tot = n + T
    order = (pos // k)[:, None]
    take = torch.ones(T, 1, dtype=torch.bool)
    idx, cnt = direct_indices(order, take, pos, k, True, n_tot)
    dense = kpool_allow(order.clamp_max(n_tot // k - 1), take, pos, n_tot, k, True) & (torch.arange(n_tot)[None] <= pos[:, None])
    idx0, cnt0 = gather_indices(dense, n)
    assert torch.equal(cnt, cnt0)
    _same_lists(idx0, idx)


def test_dense_tensor_is_not_mistaken_for_a_block_selection():
    """torch.Tensor has its own .indices() (sparse tensors): consumers must key on the class, not on `indices`"""
    t = torch.ones(4, 8, dtype=torch.bool)
    assert hasattr(t, "indices") and not isinstance(t, PoolRows)
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "kyojin_core" / "backends"
    for f in ("attn_kernels.py", "triton_dsa_gather.py", "triton_seg_prefill.py"):
        src = (root / f).read_text()
        assert 'hasattr(allow, "indices")' not in src and 'hasattr(am, "indices")' not in src, f


@pytest.mark.parametrize("select_tail", [False, True])
def test_sorted_prefix_equals_full_sort(select_tail):
    """the sort-based indexer takes the first min(visible, n_top) of a full-P order: slicing order to n_top columns gives the same keys"""
    T, n, k, n_top = 64, 900, 4, 24
    n_tot = n + T
    P = n_tot // k
    pos = n + torch.arange(T)
    gend = torch.arange(P) * k + (k - 1)
    vis = (gend[None] < pos[:, None]) if select_tail else (gend[None] <= pos[:, None])
    sc = torch.rand(T, P, generator=torch.Generator().manual_seed(7)).masked_fill(~vis, float("-inf"))
    order = torch.sort(-sc, dim=1, stable=True).indices
    cnt = vis.sum(1).clamp_max(n_top)
    take = torch.arange(P)[None, :] < cnt[:, None]
    a = direct_indices(order, take, pos, k, select_tail, n_tot)
    b = direct_indices(order[:, :n_top], take[:, :n_top], pos, k, select_tail, n_tot)
    _same_lists(b[0], a[0])
    assert torch.equal(a[1], b[1])
