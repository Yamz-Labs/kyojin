# SPDX-License-Identifier: MIT
"""the DSA indexer projections are one function (graph/tokidx.front) read by the eager, static-key and batched torch paths and by mlx"""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.tokidx import front


class _Lin:
    def linear(self, x, weight):
        return x.to(weight.dtype) @ weight.T


def test_front_matches_formula_and_static_equals_eager():
    g = torch.Generator().manual_seed(0)
    T, D, H, d = 3, 16, 4, 8
    r = lambda *s: torch.randn(*s, generator=g)
    x, wq, wk, wts = r(T, D), r(H * d, D), r(d, D), r(H, D)
    qn, qb, kn, kb = r(D), r(D), r(d), r(d)
    q, k, w = front(get_ops("torch"), _Lin().linear, x, H, d, 1e-6, qn, qb, wq, wk, kn, kb, wts)
    ln = torch.nn.functional.layer_norm
    q_ref = (ln(x, (D,), qn, qb, 1e-6) @ wq.T).reshape(T, H, d)
    k_ref = ln(x @ wk.T, (d,), kn, kb, 1e-6)
    w_ref = (x @ wts.T) * (d ** -0.5 * H ** -0.5)
    assert torch.equal(q, q_ref) and torch.equal(k, k_ref) and torch.equal(w, w_ref)
    assert q.shape == (T, H, d) and k.shape == (T, d) and w.shape == (T, H)


@pytest.mark.parametrize("quant", [False, True])
def test_mlx_selects_the_torch_keys(quant):
    """one body (graph/tokidx.buffered), two key stores: prompt, decode and verify rows, ties included"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends import mlx_dsa_indexer as MI
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.torch_ref import TorchRef
    g = torch.Generator().manual_seed(1 + quant)
    H, d, D, K = 4, 16, 48, 32
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    w = dict(q_norm=torch.ones(D), q_norm_bias=torch.zeros(D), wq=r(H * d, D), wk=r(d, D), k_norm=torch.ones(d), k_norm_bias=torch.zeros(d), wts=r(H, D))
    if quant:
        w["wk"][:] = 0                                               # equal keys: every score of a row is the same
    mw = {k: mx.array(v.numpy()) for k, v in w.items()}
    old, MI.IK_DTYPE, dev = MI.IK_DTYPE, "float32", mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        a, b, sa, sb, off = MLXBackend(), TorchRef("cpu"), MI.IdxState(None), {}, 0
        for T in (3, 20, 1, 9, 1, 40, 1, 8, 30, 1):
            x = r(T, D)
            kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6)
            got = a.token_indexer(mx.array(x.numpy()), mx.arange(off, off + T), state=sa, **kw, **mw)
            ref = b.token_indexer(x, torch.arange(off, off + T), state=sb, **kw, **w)
            off += T
            assert (got is None) == (ref is None) == (off <= K)
            assert got is None or got.mask.tolist() == ref.tolist(), (T, off)
    finally:
        MI.IK_DTYPE = old
        mx.set_default_device(dev)


def test_growing_and_static_stores_select_the_same_keys():
    from kyojin_core.backends import tokidx_static
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.tokidx import buffered
    g = torch.Generator().manual_seed(1)
    r = lambda *s: torch.randn(*s, generator=g)
    D, H, d, K = 16, 4, 8, 6
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=r(D), q_norm_bias=r(D), wq=r(H * d, D), wk=r(d, D), k_norm=r(d), k_norm_bias=r(d), wts=r(H, D))
    be, a, b, n = TorchRef("cpu"), {}, {}, 0
    for T in (3, 1, 9, 2, 1):
        x, pos = r(T, D), torch.arange(n, n + T)
        n += T
        m = [y.to_dense_mask(n) if hasattr(y, "to_dense_mask") else y for y in (be.token_indexer(x, pos, state=a, **kw), buffered(get_ops("torch"), lambda a, m: be.linear(a, weight=m), tokidx_static.KEYS, x, pos, state=b, **kw))]
        full = torch.arange(n)[None, :] <= pos[:, None]
        m = [full if y is None else y for y in m]
        assert torch.equal(*m) and (m[0].sum(1) == full.sum(1).clamp(max=K)).all()
