"""portable_sparse_gqa_core (ONE source: Metal via ext/mlx/gpu_port_glue.sparse_gqa, CUDA / HIP via ext.portable_sparse_gqa): attention over the DSA top-K key ids,
fp32 scores + softmax, vs the gather + fp32 softmax maths written out in numpy (graph/key_attn.attend_keys)."""
import numpy as np
import pytest

CASES = [  # dt, T, Hq, Hkv, D, K, N, sinks, window
    ("float16", 3, 8, 2, 64, 100, 400, False, 0),
    ("float16", 5, 4, 1, 128, 513, 2000, True, 0),
    ("bfloat16", 2, 6, 3, 96, 64, 300, False, 40),
    ("float32", 4, 8, 8, 64, 1024, 1500, True, 200),
]


def _data(T, Hq, Hkv, D, K, N, dt_np=np.float32):
    g = np.random.default_rng(7)
    q = g.standard_normal((T, Hq, D)).astype(np.float32)
    k = g.standard_normal((N, Hkv, D)).astype(np.float32)
    v = g.standard_normal((N, Hkv, D)).astype(np.float32)
    idx = np.stack([np.sort(g.choice(N, K, replace=False)) for _ in range(T)]).astype(np.int32)
    valid = g.random((T, K)) > 0.1
    valid[0, :] = valid[0, :] | (np.arange(K) < 2)
    sinks = g.standard_normal(Hq).astype(np.float32)
    pos_k = np.arange(N, dtype=np.int64)
    pos_q = (N - 1 - g.integers(0, 20, T)).astype(np.int64)
    return q, k, v, idx, valid, sinks, pos_q, pos_k


def _ref(q, k, v, idx, valid, scale, sinks, pos_q, pos_k, window):
    T, Hq, D = q.shape
    Hkv = k.shape[1]
    g = Hq // Hkv
    out = np.zeros_like(q)
    for t in range(T):
        ok = valid[t].copy()
        if window:
            ok &= (pos_q[t] - pos_k[idx[t]]) < window
        for h in range(Hq):
            kk, vv = k[idx[t], h // g], v[idx[t], h // g]
            s = np.where(ok, (kk @ q[t, h]) * scale, -np.inf)
            if sinks is not None:
                s = np.concatenate([s, [sinks[h]]])
            m = s.max()
            if not np.isfinite(m):
                continue
            e = np.exp(s - m)
            p = (e / e.sum())[:len(idx[t])]
            out[t, h] = p @ vv
    return out


def _tol(dt):
    return {"float16": 2e-3, "bfloat16": 2e-2, "float32": 1e-5}[dt]


@pytest.mark.parametrize("dt,T,Hq,Hkv,D,K,N,sk,win", CASES)
def test_metal_matches_contract(dt, T, Hq, Hkv, D, K, N, sk, win):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx import gpu_port_glue as G
    q, k, v, idx, valid, sinks, pq, pk = _data(T, Hq, Hkv, D, K, N)
    d = getattr(mx, dt)
    qm, km, vm = (mx.array(a).astype(d) for a in (q, k, v))
    got = G.sparse_gqa(qm, km, vm, mx.array(idx), mx.array(valid), D ** -0.5, mx.array(sinks) if sk else None, mx.array(pq), mx.array(pk), win)
    ref = _ref(*(np.array(a.astype(mx.float32)) for a in (qm, km, vm)), idx, valid, D ** -0.5, sinks if sk else None, pq, pk, win)
    np.testing.assert_allclose(np.array(got.astype(mx.float32)), ref, atol=_tol(dt), rtol=_tol(dt))


@pytest.mark.parametrize("dt,T,Hq,Hkv,D,K,N,sk,win", CASES)
def test_cuda_hip_matches_contract(dt, T, Hq, Hkv, D, K, N, sk, win):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU + the built ext")
    from kyojin_core.ext import portable_glue
    q, k, v, idx, valid, sinks, pq, pk = _data(T, Hq, Hkv, D, K, N)
    d = getattr(torch, dt)
    qt, kt, vt = (torch.from_numpy(a).cuda().to(d) for a in (q, k, v))
    got = portable_glue.try_portable_sparse_gqa(qt, kt, vt, torch.from_numpy(idx).cuda(), torch.from_numpy(valid).cuda(), D ** -0.5,
                                                torch.from_numpy(sinks).cuda() if sk else None, torch.from_numpy(pq).cuda(), torch.from_numpy(pk).cuda(), win)
    if got is None:
        pytest.skip("ext without portable_sparse_gqa")
    ref = _ref(qt.float().cpu().numpy(), kt.float().cpu().numpy(), vt.float().cpu().numpy(), idx, valid, D ** -0.5, sinks if sk else None, pq, pk, win)
    np.testing.assert_allclose(got.float().cpu().numpy(), ref, atol=_tol(dt), rtol=_tol(dt))
