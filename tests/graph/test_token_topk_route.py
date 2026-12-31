# SPDX-License-Identifier: MIT
"""graph/tokidx.best_keys: one route for the indexer's top-K. Every backend selects the visible keys of the stable descending sort, whichever launch serves."""
import numpy as np
import pytest

from kyojin_core.graph import tokidx as TI


@pytest.mark.parametrize("T,N,fill,core", [(1, 20000, None, True), (8, 20000, None, True), (9, 16384, None, True), (9, 16385, None, False),
                                           (15, 20000, 16, False), (16, 20000, 16, True), (64, 20000, None, False)])
def test_route(T, N, fill, core):
    sc = np.zeros((T, N), np.float16)
    launch = lambda name, out=1: lambda s, k: (name, k) if out else None
    assert TI.best_keys(sc, 5, launch("core"), launch("other"), fill) == ("core" if core else "other", 5)
    assert TI.best_keys(sc, 5, launch("core", 0), launch("other"), fill) == TI.best_keys(sc, 5, None, launch("other"), fill) == ("other", 5)


def _engines():
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_tokidx import KEYS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    yield lambda a, k: KEYS.topk(torch.from_numpy(a).to(dev), k).cpu().numpy()
    try:
        import mlx.core as mx
        from kyojin_core.ext.mlx import idx_topk as IT
    except ImportError:
        return
    old = mx.default_device()
    if mx.metal.is_available():
        mx.set_default_device(mx.gpu)
        yield lambda a, k: np.array(IT.topk(mx.array(a), k))
        mx.set_default_device(old)


@pytest.mark.parametrize("dt", [np.float16, np.float32])
@pytest.mark.parametrize("T,N", [(1, 3000), (8, 20000), (12, 20000), (20, 20000)])
def test_every_backend_selects_the_keys_of_the_stable_sort(T, N, dt):
    r = np.random.default_rng(T * N)
    a = (np.round(r.standard_normal((T, N)) * 64) / 64).astype(dt)          # ties
    a[:, N - 7:] = -np.inf
    a[0, 40:] = -np.inf                                                       # fewer finite keys than K
    want = [set(i for i in row if v[i] > -np.inf) for row, v in zip(np.argsort(-a, axis=1, kind="stable")[:, :64], a)]
    for topk in _engines():
        got = topk(a, 64)
        assert [set(int(i) for i in row if i >= 0 and v[i] > -np.inf) for row, v in zip(got, a)] == want
