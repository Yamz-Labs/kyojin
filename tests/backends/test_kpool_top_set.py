"""kpool_pf.top_set == top_order's visible ids per row (as a set), and the k-pool prefill selection it feeds
(torch_ref: take = the first min(visible, n_top) entries) gives the same dense allow mask and the same key lists."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import kpool_pf as kp  # noqa: E402
from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402

DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _scores(T, n, k, sel, g, dev, ties=False, few=False):
    n_tot = n + T
    P = n_tot // k
    pos = n + torch.arange(T)
    gend = torch.arange(P) * k + (k - 1)
    vis = (gend[None] < pos[:, None]) if sel else (gend[None] <= pos[:, None])
    sc = torch.rand(T, P, generator=g)
    if ties:                                                             # coarse values: ties everywhere, also across the cut
        sc = (sc * 64).floor() / 64
    if few:                                                              # some rows see fewer groups than n_top
        vis = vis & (torch.arange(P)[None] < torch.randint(1, P, (T, 1), generator=g))
    sc = sc.masked_fill(~vis, float("-inf"))
    return sc.to(dev), vis.to(dev), pos.to(dev), n_tot, P


def _sel(order, vis, n_top):
    cnt = vis.sum(1).clamp_max(n_top)
    order = order[:, :n_top]
    return order, torch.arange(order.shape[1], device=order.device)[None, :] < cnt[:, None]


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("ties,few", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("T,n,k,sel,n_top", [(256, 16384, 4, True, 511), (300, 8000, 4, False, 511), (128, 4000, 2, True, 100), (64, 700, 4, True, 30)])
def test_same_set_same_mask_same_ids(dev, ties, few, T, n, k, sel, n_top):
    g = torch.Generator().manual_seed(T + n + k + 3 * ties + 7 * few)
    sc, vis, pos, n_tot, P = _scores(T, n, k, sel, g, dev, ties, few)
    a = kp.top_order(sc, n_top)
    b = kp.top_set(sc, n_top)
    assert a.shape == b.shape and a.dtype == b.dtype
    seen = lambda o: torch.where((o >= 0) & vis.gather(1, o.clamp_min(0)), o, -1).sort(1).values
    assert torch.equal(seen(a), seen(b))                               # same visible ids per row (the slots past them are not taken)
    oa, ta = _sel(a, vis, n_top)
    ob, tb = _sel(b, vis, n_top)
    a, b = PoolRows(oa, ta, pos, k, sel, n_tot), PoolRows(ob, tb, pos, k, sel, n_tot)
    assert torch.equal(a.to_dense_mask(), b.to_dense_mask())
    ia, ca = a.key_lists()
    ib, cb = b.key_lists()
    assert torch.equal(ca, cb) and torch.equal(ia, ib)


def test_small_p_and_degenerate_fall_back_to_top_order():
    sc = torch.rand(8, 40)
    assert torch.equal(kp.top_set(sc, 10), kp.top_order(sc, 10))         # 5 * n_top >= P: the ordered full sort
    assert kp.top_set(sc, 0).shape == (8, 0)
