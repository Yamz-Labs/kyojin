"""MlaDsaCache memory lifecycle: the cross-layer handoff never outlives a pass nor rides a snapshot; the compressed slabs grow geometrically
(same bits as the fixed 256-row step)."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_mla_dsa as M, mlx_mla_dsa_cache as MC  # noqa: E402


def _cache(n=4):
    c = M.MlaDsaCache(n, (0, 2, 2, 1), 8)
    c.index_k, c.candidates = mx.ones((1, 4, 8)), mx.ones((1, 8, 16), mx.bool_)
    c.compress_kv, c.topk_idxs = mx.ones((1, 4, 8)), mx.ones((1, 2, 4), mx.int32)
    return c


def test_clone_and_restore_do_not_carry_the_handoff(monkeypatch):
    c = _cache()
    cl = c.clone()
    assert all(getattr(cl, k) is None for k in c.HANDOFF) and c.candidates is not None
    r = _cache()
    r.restore_from(c)
    assert all(getattr(r, k) is None for k in c.HANDOFF)


def test_last_layer_of_a_pass_drops_the_handoff(monkeypatch):
    be = M.MlxAttnMlaDsa()
    monkeypatch.setattr(M.MlxAttnMlaDsa, "_attn_mla_dsa", lambda self, x, pos, **kw: x)
    c = _cache(4)
    for layer in range(4):
        be.attn_mla_dsa(mx.zeros((2, 3)), None, state=SimpleNamespace(layer=layer, cache=c))
        assert (c.candidates is None) == (layer == 3)


def _grow(monkeypatch, num):
    monkeypatch.setattr(MC, "GROW_NUM", num)
    c = M.MlaDsaCache(1, (2,), 8)
    rng = np.random.default_rng(1)
    allv, caps = [], set()
    for _ in range(40):                                               # 40 prefill chunks of 512 rows
        v = mx.array(rng.standard_normal((1, 512, 16)).astype(np.float16))
        allv.append(v)
        c.append_compressed(0, v)
        caps.add(c._compress_buffers[0].shape[1])
    mx.eval(c.compress[0])
    return np.array(c.compress[0]), np.array(mx.concatenate(allv, 1)), len(caps)


def test_geometric_growth_same_bits_fewer_reallocs(monkeypatch):
    a, ref, na = _grow(monkeypatch, 1.25)
    b, ref2, nb = _grow(monkeypatch, 1.0)
    assert np.array_equal(a, ref) and np.array_equal(b, ref2) and np.array_equal(a, b)
    assert nb == 40 and na < 15                                       # fixed step: a new slab every chunk; +25 %: log-many
