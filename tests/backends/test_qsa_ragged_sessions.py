"""Prompt slices of several sessions through the block indexer with one projection (qsa_indexer_batch, `rows` a list): each session gets the selection, the block keys
and the open block it gets alone. The budget is small, so that blocks are really picked."""
import pytest

torch = pytest.importorskip("torch")
H, HD, D, R = 2, 32, 48, 4


def _same(a, b):
    """two allow values of one session: nothing to select, or the same visible keys"""
    if a is None or b is None:
        return a is None and b is None
    n = 400
    dense = [x if torch.is_tensor(x) else x.to_dense_mask(n) for x in (a, b)]
    return torch.equal(*dense)


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"))])
@pytest.mark.parametrize("turns", [[(211, 90, 130)], [(70, 200, 61), (92, 1, 95)], [(1, 1, 140), (40, 60, 9)]])
def test_one_projection_gives_each_session_its_own_selection(dev, turns):
    from kyojin_core.backends.torch_ref import TorchRef
    be, gen = TorchRef(dev), torch.Generator().manual_seed(3)
    r = lambda *s: torch.randn(*s, generator=gen).to(dev)
    kw = dict(n_head=H, head_dim=HD, budget=8 * R, compress_ratio=R, rope_dim=HD, rope_base=10000.0, eps=1e-6, qk=r((H + 1) * HD, D), q_norm=torch.zeros(HD, device=dev),
              k_norm=torch.zeros(HD, device=dev))
    A, B, n0, picked = [{} for _ in turns[0]], [{} for _ in turns[0]], [0] * len(turns[0]), 0
    for Ts in turns:
        x, pos = r(sum(Ts), D), torch.cat([torch.arange(n, n + t) for n, t in zip(n0, Ts)]).to(dev)
        got, at = be.qsa_indexer_batch(x, pos, states=B, rows=list(Ts), **kw), 0
        for i, t in enumerate(Ts):
            want = be.qsa_indexer(x[at:at + t], pos[at:at + t], state=A[i], **kw)
            assert _same(got[i], want)
            picked += want is not None
            at, n0[i] = at + t, n0[i] + t
            P, rem = n0[i] // R, n0[i] % R
            assert A[i]["n"] == B[i]["n"] == n0[i]
            assert torch.allclose(A[i]["blk_k"][:P].float(), B[i]["blk_k"][:P].float(), atol=1e-3)
            assert torch.allclose(A[i]["tail_k"][:rem].float(), B[i]["tail_k"][:rem].float(), atol=1e-3)
    assert picked


@pytest.mark.skipif(not torch.version.cuda or not torch.cuda.is_available(), reason="the backend whose recurrent layers pack prompt slices")
def test_the_served_backend_takes_the_shared_projection():
    from kyojin_core.backends.cuda.backend import CudaBackend
    f = CudaBackend.qsa_indexer_batch
    assert f.ragged and f.packs(CudaBackend("cuda"))
