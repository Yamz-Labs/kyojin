"""Prompt MLA over per-row key lists (PoolRows.key_lists, the indexer's selection as slot lists) equals the dense masked attention (mla_graph with the bool mask), on mx.cpu."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_mla import FixedMlaKV, MlaKV, mla_graph  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.graph.qsa_allow import key_mask  # noqa: E402

H, KV, RD, NOPE, VD = 4, 512, 64, 16, 16


class _Lists:
    """arbitrary per-row key lists behind the reading side of qsa_allow.PoolRows"""
    def __init__(self, ids): self.ids = mx.array(ids)
    def key_lists(self): return self.ids[0], None
    def to_dense_mask(self, n): return key_mask(get_ops("mlx"), self.ids[0], self.ids[0] >= 0, n)


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _run(use_ids, sinks, P=40, T=24, seed=5, fixed=False):
    rng = np.random.default_rng(seed)
    kb = mx.array(rng.normal(size=(H, KV, NOPE)).astype(np.float32) * 0.05)
    vb = mx.array(rng.normal(size=(H, VD, KV)).astype(np.float32) * 0.05)
    kw = dict(n_head=H, kv_lora=KV, rope_dim=RD, window=0, rope_base=1e4, k_b=kb, v_b=vb, rope_q=False)
    if sinks:
        kw["sinks"] = mx.array(rng.normal(size=(H,)).astype(np.float32))
    st = FixedMlaKV(P + T + 16) if fixed else MlaKV()
    mla_graph(mx.array(rng.normal(size=(P, H * (NOPE + RD))).astype(np.float32)), mx.array(rng.normal(size=(P, KV + RD)).astype(np.float32)),
              mx.arange(P, dtype=mx.int32), state=st, **kw)
    q = mx.array(rng.normal(size=(T, H * (NOPE + RD))).astype(np.float32)); kva = mx.array(rng.normal(size=(T, KV + RD)).astype(np.float32))
    S = P + T
    qpos = np.arange(P, S)[:, None]
    keep = (rng.random((T, S)) < 0.25) & (np.arange(S)[None, :] <= qpos)
    keep[np.arange(T), P + np.arange(T)] = True                                      # a row always keeps itself
    W = int(keep.sum(1).max()) + 3
    ids = np.full((1, T, W), -1, np.int32)
    for i in range(T):
        c = np.nonzero(keep[i])[0]; ids[0, i, :len(c)] = c
    return np.array(mla_graph(q, kva, mx.arange(P, S, dtype=mx.int32), _Lists(ids) if use_ids else mx.array(keep), masked=True, state=st, **kw))


@pytest.mark.parametrize("sinks", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_gather_equals_masked(sinks, fixed):
    a, b = _run(True, sinks, fixed=fixed), _run(False, sinks, fixed=fixed)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, atol=3e-4, rtol=3e-4)


def test_window_ids_equal_windowed_dense():
    """the windowed layers' key lists (mla_flash_pf.window_ids) through the reference gather equal the dense windowed attention"""
    from kyojin_core.ext.mlx import mla_flash_pf as F
    rng = np.random.default_rng(9)
    P, T, w = 70, 20, 16
    qa = mx.array(rng.normal(size=(1, H, T, KV)).astype(np.float32) * 0.1)
    qpe = mx.array(rng.normal(size=(1, H, T, RD)).astype(np.float32) * 0.1)
    rows = mx.array(rng.normal(size=(1, 1, P + T, KV + RD)).astype(np.float32) * 0.3)
    ids = F.window_ids(T, P + T, w)
    got = np.array(F.reference(qa, qpe, rows, ids, 0.2))
    r = np.array(rows[0, 0]).astype(np.float64)
    want = np.zeros((H, T, KV))
    for t in range(T):
        pos = P + t
        ks = np.arange(max(0, pos - w + 1), pos + 1)
        sc = (np.array(qa[0, :, t]).astype(np.float64) @ r[ks, :KV].T + np.array(qpe[0, :, t]).astype(np.float64) @ r[ks, KV:].T) * 0.2
        p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        want[:, t] = p @ r[ks, :KV]
    np.testing.assert_allclose(got[0], want, atol=2e-4, rtol=2e-4)
