"""Draft-tree rows through the split-K session kernel (the tail visibility is one word per row, the window counts from the row's depth), against the plain
maths in fp32 under graph/tree_rows' own mask."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import metal_nax, msattn  # noqa: E402
from kyojin_core.graph.tree_rows import TreeRows  # noqa: E402
from kyojin_core.spec.tree import DraftTree  # noqa: E402

pytestmark = pytest.mark.skipif(not (mx.metal.is_available() and metal_nax.nax_available()), reason="no tensor units")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)                 # the folder's fixture puts the tests on the CPU, where this kernel is refused


def a_tree(rng, T):
    t = DraftTree(1)
    for i in range(1, T):
        t.add(int(rng.integers(max(0, i - 4), i)) if i % 3 == 0 else i - 1, 100 + i, -float(i))
    assert len(t) == T
    return t


def plain(q, k, v, vis, scale):
    """q [1, H, T, D], k / v [1, Hk, S, D], vis [T, S] -> [T, H * D] in fp32"""
    q, k, v = (np.asarray(a.astype(mx.float32))[0] for a in (q, k, v))
    H, T, D = q.shape
    G = H // k.shape[0]
    out = np.zeros((T, H, D), np.float32)
    for h in range(H):
        s = q[h] @ k[h // G].T * scale
        s = np.where(vis, s, -np.inf)
        w = np.exp(s - s.max(-1, keepdims=True))
        out[:, h] = (w / w.sum(-1, keepdims=True)) @ v[h // G]
    return out.reshape(T, H * D)


@pytest.mark.parametrize("T,n0,window", [(16, 3000, 0), (16, 3000, 2048), (13, 5000, 0), (5, 1500, 1024), (32, 2500, 0)])
def test_tree_rows_equal_the_plain_maths(T, n0, window):
    rng = np.random.default_rng(T * 7 + n0)
    H, Hk, D, cap = 32, 2, 128, 8192
    tree = a_tree(rng, T)
    pos = mx.arange(n0, n0 + T).astype(mx.int32)
    depth, anc = TreeRows.inputs(tree, pos)
    rows = TreeRows(pos, depth, anc)
    q, k, v = (mx.array(rng.standard_normal(s).astype(np.float32) * f).astype(mx.float16)
               for s, f in (((1, H, T, D), 1.0), ((1, Hk, cap, D), 0.5), ((1, Hk, cap, D), 1.0)))
    lens = mx.array([n0 + T])
    got = msattn.sdpa_rows_sessions(q, [k], [v], D ** -0.5, lens, window, cap, tree=msattn.tree_vis(rows.words(), depth, lens - T, window))
    assert got is not None and got.shape == (T, H * D)
    vis = np.asarray(rows.visible(mx.arange(n0 + T).astype(mx.int32), window))
    want = plain(q, k[:, :, :n0 + T], v[:, :, :n0 + T], vis, D ** -0.5)
    np.testing.assert_allclose(np.asarray(got.astype(mx.float32)), want, atol=4e-3, rtol=2e-2)


def test_a_chain_tree_has_the_bits_of_the_chain():
    rng = np.random.default_rng(3)
    H, Hk, D, cap, T, n0 = 32, 2, 128, 4096, 16, 3000
    q, k, v = (mx.array(rng.standard_normal(s).astype(np.float32)).astype(mx.float16) for s in ((1, H, T, D), (1, Hk, cap, D), (1, Hk, cap, D)))
    words = mx.array((np.left_shift(1, np.arange(1, T + 1, dtype=np.int64)) - 1).astype(np.int32))
    lens = mx.array([n0 + T])
    tree = msattn.sdpa_rows_sessions(q, [k], [v], D ** -0.5, lens, 0, cap, tree=msattn.tree_vis(words, mx.arange(T), lens - T, 0))
    chain = msattn.sdpa_rows_sessions(q, [k], [v], D ** -0.5, lens, 0, cap)
    np.testing.assert_allclose(np.asarray(tree.astype(mx.float32)), np.asarray(chain.astype(mx.float32)), atol=2e-3, rtol=1e-3)


def test_a_deck_deeper_than_the_chunked_limit_is_still_refused():
    H, Hk, D, cap, T = 32, 2, 128, 4096, msattn.MAX_CHUNKED_ROWS + 8
    q, k, v = mx.zeros((1, H, T, D), dtype=mx.float16), mx.zeros((1, Hk, cap, D), dtype=mx.float16), mx.zeros((1, Hk, cap, D), dtype=mx.float16)
    assert msattn.sdpa_rows_sessions(q, [k], [v], D ** -0.5, mx.array([3000]), 0, cap) is None
