"""MLX attn_mla with the combined HF kv_b (glm5_next DSA layers: NoPE, rope_dim 0, no k_b / v_b split in the pack) == a plain numpy MLA (per-head
K = latent @ W_UK^T, V = latent @ W_UV^T, softmax(q K^T / sqrt(nope)) V, causal, optional allow mask), prefill then decode through the state; and
== the same call with the split k_b [H, R, nope] / v_b [H, vd, R] (torch mla_absorb layout). CPU fp32, random weights."""
import numpy as np
import pytest

H, NOPE, VD, R = 3, 8, 6, 16


def _data(seed, T):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((H * (NOPE + VD), R)).astype(np.float32) * R ** -0.5, rng.standard_normal((T, H * NOPE)).astype(np.float32),
            rng.standard_normal((T, R)).astype(np.float32))


def _ref(kv_b, q, lat, allow=None):
    w = kv_b.astype(np.float64).reshape(H, NOPE + VD, R)
    T = q.shape[0]
    out = np.zeros((T, H * VD))
    for h in range(H):
        K, V = lat @ w[h, :NOPE].T, lat @ w[h, NOPE:].T
        sc = q[:, h * NOPE:(h + 1) * NOPE].astype(np.float64) @ K.T * NOPE ** -0.5
        m = np.tril(np.ones((T, T), bool)) if allow is None else allow
        sc = np.where(m, sc, -np.inf)
        p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        out[:, h * VD:(h + 1) * VD] = p @ V
    return out


def _run(kv_b, q, lat, steps, allow=None, split=False, fixed=False):
    import mlx.core as mx
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state, new_state_fixed
    be = MLXBackend()
    st = (new_state_fixed(64) if fixed else new_state)("kv0", {"kind": "kv", "kv_lora": R})
    w = mx.array(kv_b)
    kw = dict(n_head=H, kv_lora=R, rope_dim=0, window=0, masked=allow is not None, state=st)
    if split:
        wr = kv_b.reshape(H, NOPE + VD, R)
        kw.update(k_b=mx.array(np.ascontiguousarray(wr[:, :NOPE].transpose(0, 2, 1))), v_b=mx.array(np.ascontiguousarray(wr[:, NOPE:])))
    else:
        kw["kv_b"] = w
    outs, off = [], 0
    for T in steps:
        al = None if allow is None else mx.array(allow[off:off + T, :off + T])
        outs.append(np.array(be.attn_mla(mx.array(q[off:off + T]), mx.array(lat[off:off + T]), mx.arange(off, off + T, dtype=mx.int32), al, **kw)))
        off += T
    return np.concatenate(outs, 0)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("seed,steps", [(0, (11, 1, 1)), (1, (5, 3, 1, 1))])
def test_mlx_attn_mla_combined_kv_b_equals_plain_mla(seed, steps, fixed):
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)
    kv_b, q, lat = _data(seed, sum(steps))
    got = _run(kv_b, q, lat, steps, fixed=fixed)
    np.testing.assert_allclose(got, _ref(kv_b, q, lat), rtol=0, atol=2e-5)
    np.testing.assert_allclose(got, _run(kv_b, q, lat, steps, split=True), rtol=0, atol=1e-6)


@pytest.mark.parametrize("fixed", [False, True])
def test_mlx_attn_mla_combined_kv_b_with_allow_mask(fixed):
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)
    steps = (9, 1, 1)
    T = sum(steps)
    kv_b, q, lat = _data(2, T)
    rng = np.random.default_rng(5)
    allow = np.tril(rng.random((T, T)) < 0.6)
    allow[np.arange(T), np.arange(T)] = True                                   # every row keeps itself
    np.testing.assert_allclose(_run(kv_b, q, lat, steps, allow=allow, fixed=fixed), _ref(kv_b, q, lat, allow), rtol=0, atol=2e-5)
