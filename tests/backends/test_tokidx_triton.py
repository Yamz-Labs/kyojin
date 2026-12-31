"""Fused Triton token-indexer scores (GPU) and the sparse top-K GQA (torch, any device) vs their dense references."""
import math

import pytest

from kyojin_core.graph import tokidx as TI

torch = pytest.importorskip("torch")
from kyojin_core.graph.key_attn import attend_keys  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from _allow_idx import allow_to_idx  # noqa: E402


@pytest.mark.parametrize("T,N,Hq,Hkv,K", [(7, 50, 4, 2, 16), (20, 300, 8, 2, 64), (3, 40, 6, 6, 40)])
def test_sparse_gqa_equals_dense_mask(T, N, Hq, Hkv, K):
    g = torch.Generator().manual_seed(1)
    D = 16
    q, k, v = torch.randn(T, Hq, D, generator=g), torch.randn(N, Hkv, D, generator=g), torch.randn(N, Hkv, D, generator=g)
    sc = torch.randn(T, N, generator=g)
    sc[:, N // 2:] = sc[:, N // 2:].round()                                  # ties
    pos = torch.randint(N // 4, N, (T,), generator=g)
    vis = torch.arange(N)[None, :] <= pos[:, None]
    sc = sc.masked_fill(~vis, -math.inf)
    top = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K]
    allow = torch.zeros(T, N, dtype=torch.bool).scatter_(1, top, True) & vis
    scale = D ** -0.5
    s = torch.einsum("thgd,nhd->thgn", q.reshape(T, Hkv, Hq // Hkv, D), k) * scale
    s = s.masked_fill(~allow[:, None, None, :], -math.inf)
    ref = torch.einsum("thgn,nhd->thgd", torch.softmax(s, -1), v).reshape(T, Hq, D)
    idx, valid = allow_to_idx(allow, K)
    assert torch.equal(valid.sum(1), allow.sum(1))
    got = attend_keys(get_ops("torch"), q, k, v, idx, valid, scale)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_sparse_gqa_empty_row_is_zero():
    q, k, v = torch.randn(2, 2, 8), torch.randn(10, 1, 8), torch.randn(10, 1, 8)
    allow = torch.zeros(2, 10, dtype=torch.bool)
    allow[1, 3] = True
    idx, valid = allow_to_idx(allow, 4)
    out = attend_keys(get_ops("torch"), q, k, v, idx, valid, 0.3)
    assert torch.all(out[0] == 0) and torch.allclose(out[1], v[3, 0][None, :].expand(2, -1))


try:
    from kyojin_core.backends import tokidx_triton as tt
except ImportError:
    tt = None
cuda = pytest.mark.skipif(tt is None or not torch.cuda.is_available(), reason="needs triton + a GPU")


def _ref(q, ik, w, pos, ipos):
    sc = (torch.relu(torch.einsum("thd,nd->thn", q, ik)) * w[:, :, None]).sum(1)
    return sc.masked_fill(~(ipos[None, :] <= pos[:, None]), float("-inf"))


@cuda
@pytest.mark.parametrize("T,N,H,D", [(5, 100, 4, 128), (70, 3000, 4, 64), (33, 129, 2, 32)])
def test_fused_scores_close(T, N, H, D):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(2)
    q, ik, w = (torch.randn(*s, generator=g, device=dev) for s in ((T, H, D), (N, D), (T, H)))
    ipos = torch.arange(N, device=dev)
    pos = torch.randint(0, N, (T,), generator=g, device=dev)
    ref, got = _ref(q, ik, w, pos, ipos), tt.token_scores(q, ik, w, pos, ipos)
    assert torch.equal(torch.isinf(ref), torch.isinf(got))
    m = ~torch.isinf(ref)
    assert torch.allclose(got[m], ref[m], atol=1e-3, rtol=1e-4)
    g2 = tt.token_scores(q, ik, w, pos, ipos, 17, 90)
    assert torch.equal(g2, got[:, 17:90])
