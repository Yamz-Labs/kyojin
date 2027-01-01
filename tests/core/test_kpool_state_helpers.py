"""torch_ref k-pool / QSA state helpers (first-use init and doubling growth keep old rows)."""
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

from kyojin_core.backends.torch_block_ops import TorchBlockOps
from kyojin_core.graph.kpool_block import grow_blocks as grow_kpool, init_buffers
from kyojin_core.graph.kpool_plan import INIT_BLOCKS
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.qsa_block import grow_blocks


def test_kpool_init_then_grow_keeps_rows():
    st = {"max_ctx": 4096}
    init_buffers(get_ops("torch"), st, 8, 4, torch.empty(0))
    assert st["n"] == 0 and st["gt_buf"].shape == (4, 8) and st["pk"].shape[0] == INIT_BLOCKS      # a first bucket whatever the served ctx: it grows with the rows
    st["pk"][3] = 7.0
    before = st["pk"].shape[0]
    grow_kpool(get_ops("torch"), st, before - 1, 4, torch.empty(0))
    assert st["pk"].shape[0] == before                       # already big enough: untouched
    grow_kpool(get_ops("torch"), st, before + 1, 4, torch.empty(0))
    assert st["pk"].shape[0] == max(before + 1 + 64, 2 * before) and float(st["pk"][3, 0]) == 7.0
    assert int(st["_gend"][5]) == 5 * 4 + 3 and st["_gend"].shape[0] == st["pk"].shape[0]
    pk = st["pk"]
    init_buffers(get_ops("torch"), st, 8, 4, torch.empty(0))
    assert st["pk"] is pk                                    # init is a no-op once the state exists


def test_rows_mm_routes_quantized_weight_through_backend_linear():
    """Quantized kpool indexer weights (not raw tensors, no .dtype) route through be.linear and return float32."""
    from kyojin_core.graph.kpool_block import rows_mm

    class _QWeight:
        def __init__(self, w):
            self._w = w

    calls = []

    class _Spy:
        def linear(self, a, *, weight):
            calls.append((a.shape, weight))
            return (a.float() @ weight._w.float().T).half()

    g = torch.Generator().manual_seed(4)
    w_dense = torch.randn(16, 32, generator=g).half()
    qw = _QWeight(w_dense)
    assert not hasattr(qw, "dtype")
    o = get_ops("torch")
    for T in (1, 12):
        a = torch.randn(T, 32, generator=g)
        y = rows_mm(_Spy(), o, a, qw)
        assert y.dtype == torch.float32
        torch.testing.assert_close(y, (a.float() @ w_dense.float().T).half().float(), rtol=0, atol=0)
    assert len(calls) == 2 and all(w is qw for _, w in calls)


def test_blk_grow_keeps_rows():
    st = {"blk_k": torch.ones(4, 16)}
    ops = TorchBlockOps("cpu")
    grow_blocks(ops, st, 3)
    assert st["blk_k"].shape[0] == 4
    grow_blocks(ops, st, 10)
    assert st["blk_k"].shape[0] == 74 and float(st["blk_k"][3, 0]) == 1.0 and float(st["blk_k"][4, 0]) == 0.0
    assert st["_blk_ids"].tolist() == list(range(74))


def _qsa_run(dev, steps, N=1, seed=0):
    """the qsa indexer over `steps` rows per call -> dense masks; N > 1: the last calls (1 row) batched over N sessions"""
    from kyojin_core.backends.torch_ref import TorchRef
    H, HD, R, D = 2, 128, 4, 48
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: (torch.randn(*s, generator=g) * 0.1).to(dev)                                    # noqa: E731
    be, kw = TorchRef(dev), dict(n_head=H, head_dim=HD, budget=16, compress_ratio=R, rope_dim=64, rope_base=1e4, eps=1e-6)
    kw.update(qk=r((H + 1) * HD, D), q_norm=r(H, HD), k_norm=r(HD))
    sts, n, out = [{"max_ctx": 1024} for _ in range(N)], [0] * N, []
    for T in steps:
        xs = [r(T, D) * 10 for _ in range(N)]
        ps = [torch.arange(p, p + T, device=dev) for p in n]
        a = be.qsa_indexer_batch(torch.cat(xs), torch.cat(ps), states=sts, rows=T, **kw) if N > 1 and T == 1 else None
        one = [be.qsa_indexer(x, p, state=st, **kw) for x, p, st in zip(xs, ps, sts)] if a is None else a
        n = [p + T for p in n]
        out.append([m if m is None or torch.is_tensor(m) else m.to_dense_mask(k) for m, k in zip(one, n)])
    return out, sts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU step kernels")
@pytest.mark.parametrize("N", [1, 3])
def test_static_step_selects_what_the_pooled_pass_selects(N):
    steps = (33, 1, 1, 1, 7, 1, 1, 1, 1, 1, 24, 1, 1)
    (gpu, sg), (cpu, sc) = _qsa_run("cuda:0", steps, N), _qsa_run("cpu", steps, N)
    for T, a, b in zip(steps, gpu, cpu):
        for m, ref in zip(a, b):
            assert (m if m is None else m.cpu()[-1].tolist()) == (ref if ref is None else ref[-1].tolist()), T
    for a, b in zip(sg, sc):
        assert a["n"] == b["n"] == sum(steps)
        torch.testing.assert_close(a["blk_k"][:sum(steps) // 4].cpu(), b["blk_k"][:sum(steps) // 4], rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU step kernels")
def test_step_scores_rank_like_the_matmul_form():
    """block_scores (einsum, / sqrt(hd)) against the matmul form of the captured step: same top blocks"""
    from kyojin_core.graph.qsa_allow import block_scores
    ops, g = TorchBlockOps("cuda:0"), torch.Generator().manual_seed(1)
    bk, same = torch.randn(4096, 128, generator=g).cuda(), 0
    for i in range(64):
        T = 1 + i % 4
        q, cc = torch.randn(T, 4, 128, generator=g).cuda(), torch.full((T, 1), 4000).cuda()
        sc = block_scores(ops, q, bk, cc, 128)
        old = (q.reshape(T * 4, 128) @ bk.T).reshape(T, 4, 4096).clamp(min=0).sum(1) * 128 ** -0.5
        old = torch.where(torch.arange(4096).cuda()[None] < cc, old, float("-inf"))
        same += bool(torch.equal(sc, old))
        a, b = ops.top_blocks(sc, 128, single=T == 1), ops.top_blocks(old, 128, single=T == 1)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), (i, same)
