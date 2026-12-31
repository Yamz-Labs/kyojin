"""kv/qc_rows.attend_sel with a RowIndexAllow (per-row token ids, -1 padded): same result as the equivalent dense bool mask, on packed k6v6 / k4v4,
for the gathered (T <= ROWIDX_GATHER_T) and the dense (prefill-sized T) route. Regression: 'RowIndexAllow' object has no attribute 'to'."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.qsa_allow import RowIndexAllow  # noqa: E402
from kyojin_core.kv import qc_rows as R  # noqa: E402
from kyojin_core.kv import qc_static as QC  # noqa: E402

NH, NKV, HD = 8, 2, 64


def _state(n, kb, vb, seed=0):
    g = torch.Generator().manual_seed(seed)
    st = {}
    QC.alloc(st, n, NKV, HD, kb, vb, "cpu")
    for k in ("kk", "vv"):
        st[k][:, :n] = torch.randint(-2 ** 31, 2 ** 31 - 1, st[k][:, :n].shape, generator=g, dtype=torch.int64).to(torch.int32)
    for k in ("sk", "sv"):
        st[k][:, :n] = (torch.rand(st[k][:, :n].shape, generator=g) * 0.2 + 0.01).half()
    st["n"] = n
    return st


def _rows(n0, T, kpad=48, seed=1):
    g = torch.Generator().manual_seed(seed)
    idx = torch.full((T, kpad), -1, dtype=torch.int32)
    for t in range(T):
        vis = n0 + t + 1
        c = torch.randperm(vis, generator=g)[: min(vis, kpad - 1)]
        c = torch.unique(torch.cat([c, torch.tensor([n0 + t])]))
        idx[t, : c.numel()] = c.int()
    return RowIndexAllow(idx)


@pytest.mark.parametrize("bits", [(6, 6), (4, 4), (8, 4)])
@pytest.mark.parametrize("T", [1, 5, 20])
def test_row_index_allow_matches_dense_mask(bits, T):
    n0 = 40
    st = _state(n0 + T, *bits)
    q = torch.randn(T, NH * HD, generator=torch.Generator().manual_seed(4))
    a = _rows(n0, T)
    dense = a.to_dense_mask(n0 + T)
    got = R.attend_sel(st, q, n0, a, n_head=NH, n_kv=NKV, head_dim=HD)
    want = R.attend_sel(st, q, n0, dense, n_head=NH, n_kv=NKV, head_dim=HD)
    assert got.shape == (T, NH * HD)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), float((got - want).abs().max())


def test_both_routes_agree(monkeypatch):
    n0, T = 30, 6
    st = _state(n0 + T, 6, 6)
    q = torch.randn(T, NH * HD, generator=torch.Generator().manual_seed(2))
    a = _rows(n0, T)
    g = R.attend_sel(st, q, n0, a, n_head=NH, n_kv=NKV, head_dim=HD)
    monkeypatch.setattr(R, "ROWIDX_GATHER_T", 0)
    d = R.attend_sel(st, q, n0, a, n_head=NH, n_kv=NKV, head_dim=HD)
    assert torch.allclose(g, d, atol=1e-4, rtol=1e-4)
