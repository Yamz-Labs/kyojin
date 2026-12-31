"""tokidx_stream: sampled-bound + candidate buffer + exact selection == the stable-sort selection of the same scores (ties -> earliest keys); failing rows fall back."""
import pytest

torch = pytest.importorskip("torch")
S = pytest.importorskip("kyojin_core.backends.tokidx_stream")


def _ref(q, ik, w, pos, ipos, K):
    sc = S._scores_torch(q, ik, w, pos, ipos)
    idx = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K]
    vis = ipos[None, :] <= pos[:, None]
    return torch.gather(vis, 1, idx), idx


def _mask(idx, valid, N):
    m = torch.zeros(idx.shape[0], N, dtype=torch.bool)
    r, c = valid.nonzero(as_tuple=True)
    m[r, idx[r, c]] = True
    return m


def _case(T, N, H, d, K, seed, quant=None, **kw):
    g = torch.Generator().manual_seed(seed)
    q, ik, w = torch.randn(T, H, d, generator=g), torch.randn(N, d, generator=g), torch.randn(T, H, generator=g)
    if quant:                                                           # coarse values -> many equal scores (relu zeros + ties)
        ik = (ik * quant).round() / quant
        q = (q * quant).round() / quant
    ipos, pos = torch.arange(N), torch.arange(N - T, N)
    got_i, got_v = S.topk_rows(q, ik, w, pos, ipos, K, **kw)
    rv, ri = _ref(q, ik, w, pos, ipos, K)
    assert torch.equal(_mask(got_i, got_v, N), _mask(ri, rv, N))
    return got_i, got_v


@pytest.mark.parametrize("quant", [None, 2])
def test_equals_stable_sort_selection(quant):
    _case(24, 4096, 4, 16, 64, 0, quant=quant, S=8, cap=256)


def test_short_context_and_fewer_visible_than_k():
    _case(8, 300, 2, 8, 64, 1, S=4, cap=128)                           # N < 8*S*...: exact path
    g = torch.Generator().manual_seed(2)
    N, T, K = 2048, 16, 256
    q, ik, w = torch.randn(T, 2, 8, generator=g), torch.randn(N, 8, generator=g), torch.randn(T, 2, generator=g)
    ipos, pos = torch.arange(N), torch.arange(100, 100 + T)             # rows see ~100 keys < K
    i, v = S.topk_rows(q, ik, w, pos, ipos, K, S=8, cap=512)
    rv, ri = _ref(q, ik, w, pos, ipos, K)
    assert torch.equal(_mask(i, v, N), _mask(ri, rv, N))


def test_overflowing_buffer_falls_back_exact():
    _case(16, 4096, 2, 8, 128, 3, quant=1, S=8, cap=160)               # heavy ties: count(score >= lo) > cap -> exact rows


def test_sample_bound_actually_prunes():
    g = torch.Generator().manual_seed(4)
    T, N, K = 8, 8192, 64
    q, ik, w = torch.randn(T, 2, 16, generator=g), torch.randn(N, 16, generator=g), torch.rand(T, 2, generator=g)
    ipos, pos = torch.arange(N), torch.arange(N - T, N)
    nvis = torch.searchsorted(ipos, pos, right=True)
    lo = S._bound(q, ik, w, pos, ipos, nvis, K, 16)
    cs, ci, cnt = S._cands_torch(q, ik, w, pos, ipos, lo, 4 * K)
    assert (cnt >= K).all() and (cnt <= 8 * K).all() and int(cnt.max()) < N // 8
