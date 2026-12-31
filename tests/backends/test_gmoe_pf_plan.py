"""the tile plan of the padded grouped prefill kernels: same (te, rowmap, maxt) as the bincount reference, and no host-syncing op (bincount) so the >8-row
decode / verify MoE step can be graph-captured (--slots 16 on Strix)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.moe_sort import padded_rows  # noqa: E402
from kyojin_core.graph.grouped_experts import tiles  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

E_ = 128


def _plan(sel, E, TM):
    flat = sel.reshape(-1)
    t = tiles(get_ops("torch"), flat, E, TM, flat.numel())
    return *padded_rows(t, flat), t.n


def _ref(sel, TM=64, E=E_):
    P = sel.numel()
    maxt = P // TM + E
    flat = sel.reshape(-1).long()
    order = torch.argsort(flat, stable=True)
    es = flat[order]
    counts = torch.bincount(flat, minlength=E)
    tp = (counts + TM - 1) // TM
    cum = torch.cumsum(tp, 0)
    off = torch.cumsum(counts, 0) - counts
    pos = (cum - tp)[es] * TM + (torch.arange(P) - off[es])
    rowmap = torch.full((maxt * TM,), -1, dtype=torch.int32)
    rowmap[pos] = order.int()
    ar = torch.arange(maxt)
    te = torch.searchsorted(cum, ar, right=True)
    te = torch.where(ar < cum[-1], te, torch.full_like(te, -1)).int()
    return te, rowmap, maxt


@pytest.mark.parametrize("T", [9, 16, 100])
def test_plan_matches_reference(T):
    g = torch.Generator().manual_seed(T)
    sel = torch.stack([torch.randperm(E_, generator=g)[:8] for _ in range(T)]).int()
    te, rm, mx = _plan(sel, E_, 64)
    rte, rrm, rmx = _ref(sel)
    assert mx == rmx and torch.equal(te, rte) and torch.equal(rm, rrm)


def test_plan_has_no_host_sync(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("torch.bincount syncs the host: breaks graph capture")
    monkeypatch.setattr(torch, "bincount", boom)
    sel = torch.randint(0, E_, (16, 8), dtype=torch.int32)
    _plan(sel, E_, 64)
