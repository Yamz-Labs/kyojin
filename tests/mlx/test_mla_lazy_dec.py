"""Decode / verify rows (T <= 8) of an indexer layer over the per-row key lists (PoolRows.key_lists) equal the dense masked attention, for a rope (64) and a NoPE (0) latent,
on the GPU (the list kernel, KIND 2) and on the CPU (the list -> dense mask fallback)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_mla import FixedMlaKV, mla_graph  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.graph.qsa_allow import key_mask  # noqa: E402

H, KV, NOPE, VD = 4, 512, 16, 16


class _Lists:
    """arbitrary per-row key lists behind the reading side of qsa_allow.PoolRows"""
    def __init__(self, ids): self.ids = mx.array(ids)
    def key_lists(self): return self.ids[0], None
    def to_dense_mask(self, n): return key_mask(get_ops("mlx"), self.ids[0], self.ids[0] >= 0, n)


@pytest.fixture(params=["cpu", "gpu"])
def dev(request):
    if request.param == "gpu" and not mx.metal.is_available():
        pytest.skip("no GPU")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == "cpu" else mx.gpu)
    yield request.param
    mx.set_default_device(prev)


def _run(lazy, rd, T, sinks, window, seed=3, P=600):
    rng = np.random.default_rng(seed)
    kb = mx.array(rng.normal(size=(H, KV, NOPE)).astype(np.float32) * 0.05)
    vb = mx.array(rng.normal(size=(H, VD, KV)).astype(np.float32) * 0.05)
    kw = dict(n_head=H, kv_lora=KV, rope_dim=rd, window=window, rope_base=1e4, k_b=kb, v_b=vb, rope_q=False)
    if sinks:
        kw["sinks"] = mx.array(rng.normal(size=(H,)).astype(np.float32))
    st = FixedMlaKV(P + 64)
    mla_graph(mx.array(rng.normal(size=(P, H * (NOPE + rd))).astype(np.float32)), mx.array(rng.normal(size=(P, KV + rd)).astype(np.float32)), mx.arange(P, dtype=mx.int32), state=st, **kw)
    q = mx.array(rng.normal(size=(T, H * (NOPE + rd))).astype(np.float32))
    kva = mx.array(rng.normal(size=(T, KV + rd)).astype(np.float32))
    S = P + T
    keep = (rng.random((T, S)) < 0.1) & (np.arange(S)[None, :] <= (P + np.arange(T))[:, None])
    keep[np.arange(T), P + np.arange(T)] = True
    W = int(keep.sum(1).max()) + 5
    ids = np.full((1, T, W), -1, np.int32)
    for i in range(T):
        c = np.nonzero(keep[i])[0]
        ids[0, i, :len(c)] = c
    pos = mx.arange(P, S, dtype=mx.int32)
    if lazy:
        return np.array(mla_graph(q, kva, pos, _Lists(ids), masked=True, state=st, **kw))
    return np.array(mla_graph(q, kva, pos, _Lists(ids).to_dense_mask(S), masked=True, state=st, **kw))


@pytest.mark.parametrize("rd", [0, 64])
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("sinks", [False, True])
def test_lazy_dec_equals_dense(dev, rd, T, sinks):
    a, b = _run(True, rd, T, sinks, 0), _run(False, rd, T, sinks, 0)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, atol=2e-3, rtol=2e-3)
