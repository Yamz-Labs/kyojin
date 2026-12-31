"""token_indexer: the row-blocked path selects exactly the keys of the dense path, ties included."""
import pytest

from kyojin_core.graph import tokidx as TI

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_ref as TR  # noqa: E402


def _run(be, T, N0, H, d, K, seed, quant):
    g = torch.Generator().manual_seed(seed)
    D = 48
    mk = lambda *s: torch.randn(*s, generator=g)
    q_norm, q_nb, k_norm, k_nb = torch.ones(D) , torch.zeros(D), torch.ones(d), torch.zeros(d)
    wq, wk, wts = mk(H * d, D) * 0.2, mk(d, D) * 0.2, mk(H, D) * 0.2
    if quant:                                    # coarse values: many equal scores and relu-0 rows
        wq, wk = (wq * 2).round() / 2, (wk * 2).round() / 2
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=q_norm, q_norm_bias=q_nb, wq=wq, wk=wk, k_norm=k_norm, k_norm_bias=k_nb, wts=wts)
    st = {}
    x0 = mk(N0, D)
    be.token_indexer(x0, torch.arange(N0), state=st, **kw)           # earlier prompt part (cache rows)
    x = mk(T, D)
    return be.token_indexer(x, torch.arange(N0, N0 + T), state=st, **kw)


@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("T,N0,K", [(40, 200, 64), (33, 700, 100), (16, 90, 64)])
def test_chunked_equals_dense(monkeypatch, quant, T, N0, K):
    be = TR.TorchRef("cpu")
    monkeypatch.setattr(TI, "DENSE_ELEMS", 1 << 62)
    ref = _run(be, T, N0, 4, 16, K, 3, quant)
    monkeypatch.setattr(TI, "DENSE_ELEMS", 0)
    monkeypatch.setattr(TI, "BLOCK_ELEMS", 4 * (N0 + T) * 7)        # tiny blocks: 7 rows at a time, a ragged last block
    got = _run(be, T, N0, 4, 16, K, 3, quant)
    assert ref is not None and got is not None
    assert torch.equal(ref, got)


def test_negative_zero_scores_tie_with_zero(monkeypatch):
    """all-negative weights + relu: sums of -0.0 and +0.0 must tie (earliest key wins) in the key-encoded top-K as in the stable sort"""
    be = TR.TorchRef("cpu")
    g = torch.Generator().manual_seed(5)
    H, d, K, D, N0, T = 4, 16, 8, 24, 60, 20
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=torch.ones(D), q_norm_bias=torch.zeros(D), k_norm=torch.ones(d), k_norm_bias=torch.zeros(d),
              wq=torch.randn(H * d, D, generator=g) * 0.2, wk=torch.randn(d, D, generator=g) * 0.2, wts=-torch.rand(H, D, generator=g).abs() - 1.0)
    xs = [torch.randn(N0, D, generator=g), torch.randn(T, D, generator=g)]
    outs = []
    for dense in (True, False):
        monkeypatch.setattr(TI, "DENSE_ELEMS", (1 << 62) if dense else 0)
        monkeypatch.setattr(TI, "BLOCK_ELEMS", (1 << 62) if dense else H * (N0 + T) * 3)
        st = {}
        be.token_indexer(xs[0], torch.arange(N0), state=st, **kw)
        outs.append(be.token_indexer(xs[1], torch.arange(N0, N0 + T), state=st, **kw))
    assert torch.equal(outs[0], outs[1])


@pytest.mark.parametrize("quant", [False, True])
def test_exact_rows_equal_stable_dense_sort(monkeypatch, quant):
    """the exact fallback selects the K keys of the dense stable sort (score desc, earliest key), ties included; topk_ids also in its order"""
    from kyojin_core.backends import tokidx_stream as TS
    from kyojin_core.backends.tokidx_scores import tokidx_scores_torch
    g = torch.Generator().manual_seed(7)
    T, H, d, N, K = 6, 4, 16, 150, 24
    q, ik, w = torch.randn(T, H, d, generator=g), torch.randn(N, d, generator=g), torch.randn(T, H, generator=g)
    if quant:
        q, ik = (q * 2).round() / 2, (ik * 2).round() / 2
    pos, ipos = torch.arange(N - T, N), torch.arange(N)
    sc = tokidx_scores_torch(q, ik, w, pos, ipos)
    ref = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K]
    monkeypatch.setattr(TI, "BLOCK_ELEMS", H * N * 4)
    idx, valid = TS.exact_rows(q, ik, w, pos, ipos, K)
    assert valid.all() and torch.equal(idx.sort(-1).values, ref.sort(-1).values)
    assert torch.equal(TS.topk_ids(sc, K), ref)


def test_a_slice_streams_by_its_shape():
    K = 2048
    assert TI.streams(512, 4, 32768, K) and TI.streams(128, 4, 32768, K) and TI.streams(64, 4, 131072, K)
    assert not TI.streams(64, 4, 32768, K) and not TI.streams(32, 4, 131072, K) and not TI.streams(2048, 4, 8192, K)
    assert TI.streams(8192, 4, 4096, K)                                 # the memory bound, whatever is the faster
