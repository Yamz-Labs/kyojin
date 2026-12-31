# SPDX-License-Identifier: MIT
"""graph/key_attn.attend_keys on every array library: grouped heads, sinks, a window, a row without a key, against numpy; any row block gives the same result."""
import functools

import numpy as np
import pytest

from kyojin_core.graph import key_attn as KA
from kyojin_core.graph.ops import get_ops


def _want(q, k, v, ids, ok, scale, sinks, pos_q, pos_k, window):
    T, Hq, D = q.shape
    out, g = np.zeros_like(q), Hq // k.shape[1]
    for t in range(T):
        keep = [i for i, s in zip(ids[t], ok[t]) if s and (not window or pos_q[t] - pos_k[i] < window)]
        for h in range(Hq if keep else 0):
            e = np.exp(np.append(k[keep, h // g] @ q[t, h] * scale, [] if sinks is None else sinks[h]).astype(np.float64))
            out[t, h] = (e / e.sum())[:len(keep)] @ v[keep, h // g]
    return out


@pytest.mark.parametrize("fw,mod", [("torch", "torch"), ("mlx", "mlx.core")])
@pytest.mark.parametrize("T", [2, 11])
@pytest.mark.parametrize("sinks,window", [(True, 0), (True, 30), (False, 30)])
def test_attend_keys(fw, mod, T, sinks, window, monkeypatch):
    xp = pytest.importorskip(mod)
    if fw == "mlx":
        monkeypatch.setattr(xp, "einsum", functools.partial(xp.einsum, stream=xp.cpu))       # the GPU's fp32 matmul drops low mantissa bits
    o, r = get_ops(fw), np.random.default_rng(T)
    N, Hq, Hkv, D, K = 50, 8, 2, 16, 12
    q, k, v = (r.standard_normal(s).astype(np.float32) for s in ((T, Hq, D), (N, Hkv, D), (N, Hkv, D)))
    ids, ok = np.stack([r.permutation(N)[:K] for _ in range(T)]), r.random((T, K)) > 0.2
    if sinks:
        ok[1] = False                                    # a row without a key
    sk, pos_q, pos_k = np.linspace(-1, 1, Hq).astype(np.float32) if sinks else None, np.full(T, N), np.arange(N)
    want = _want(q, k, v, ids, ok, 0.25, sk, pos_q, pos_k, window)
    a = [o.asarray(x) for x in (q, k, v, ids, ok)]
    kw = dict(sinks=None if sk is None else o.asarray(sk), pos_q=o.asarray(pos_q), pos_k=o.asarray(pos_k), window=window)
    whole = o.to_numpy(KA.attend_keys(o, *a, 0.25, **kw))
    if sinks:
        np.testing.assert_allclose(whole, want, atol=1e-5)
    else:
        seen = [any(s and N - i < window for i, s in zip(ids[t], ok[t])) for t in range(T)]
        np.testing.assert_allclose(whole[seen], want[seen], atol=1e-5)
    monkeypatch.setattr(KA, "ROW_ELEMS", 3 * K * Hkv * D)
    np.testing.assert_allclose(o.to_numpy(KA.attend_keys(o, *a, 0.25, **kw)), whole, atol=1e-6)
