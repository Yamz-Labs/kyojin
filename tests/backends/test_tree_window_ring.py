# SPDX-License-Identifier: MIT
"""a draft tree over a sliding-window ring: the split-K kernel = the masked softmax over the keys of the text positions each row sees, before the ring
is full, across its seam and long after it wrapped (Triton, CUDA and HIP)"""
import pytest

from kyojin_core.graph.tree_rows import TreeRows
from kyojin_core.spec import tree as ST


def _tree(T):
    lv = [[(10 * d + i, p) for i, p in enumerate((.5, .25, .15, .1))] for d in range(7)]
    return ST.build(1, [lev[0][0] for lev in lv], lv, rows=T)


@pytest.mark.parametrize("n_kv,D", [(2, 128), (8, 128), (4, 256)])
@pytest.mark.parametrize("T", [8, 16, 32])
@pytest.mark.parametrize("n", [5, 250, 505, 640, 1595, 3000])
def test_window_ring(n_kv, D, T, n):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / HIP device")
    from kyojin_core.backends.triton_gqa import attn_static_splitk
    torch.manual_seed(n)
    g, W, cap, dev = 16 // n_kv, 256, 800, "cuda"
    kt, vt = (torch.randn(n_kv, n + T, D, device=dev).half() for _ in "kv")        # one row per slot position of the text so far + the pass
    K, V = (torch.randn(n_kv, cap, D, device=dev).half() for _ in "kv")            # slots never written hold noise
    lo = max(0, n + T - cap)
    at = torch.arange(lo, n + T, device=dev)
    K[:, at % cap], V[:, at % cap] = kt[:, lo:], vt[:, lo:]
    q, pos = torch.randn(n_kv, T * g, D, device=dev).half(), torch.arange(n, n + T, device=dev)
    tr = TreeRows(pos, *TreeRows.inputs(_tree(T), pos))
    m = tr.to_dense_mask(n + T, window=W).repeat_interleave(g, 0)[None]
    sc = (q.float() @ kt.float().transpose(1, 2)) * D ** -0.5
    ref = torch.softmax(sc.masked_fill(~m, float("-inf")), -1) @ vt.float()
    got = attn_static_splitk(q, K, V, pos, g, tree=tr.words(depths=True), window=W).float()
    assert float((got - ref).abs().max()) < 2e-3
