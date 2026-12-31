"""Inkling 2 blocks of the MLX backend vs a numpy oracle written from the reference maths (tiny shapes; no kyojin_mlx needed)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backend import get_backend  # noqa: E402
import kyojin_core.backends.mlx  # noqa: E402,F401

B = get_backend("mlx")
rng = np.random.default_rng(0)


@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    """the fp32 numpy oracle needs the fp32 residual stream (the default is the 16-bit V1 stream since 4df15fcc1); the backend reads it once, so pin it"""
    monkeypatch.setitem(B.__dict__, "_stream", mx.float32)


def rms(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


MM = 1e-2        # Metal fp32 matmul / einsum is ~3e-3 relative (measured: 0.03 abs on values ~11); element-wise ops are 5e-7


def close(a, b, tol=2e-5):
    np.testing.assert_allclose(np.array(a), b, atol=tol, rtol=tol)


def test_embed_and_gate_and_head():
    tab = rng.normal(size=(20, 8)).astype(np.float32); nw = rng.normal(size=8).astype(np.float32)
    close(B.embed([3, 5], norm_eps=1e-6, table=mx.array(tab), norm=mx.array(nw)), rms(tab[[3, 5]], 1e-6) * nw)
    x, g = rng.normal(size=(3, 8)).astype(np.float32), rng.normal(size=(3, 8)).astype(np.float32)
    close(B.sigmoid_gate(mx.array(x), mx.array(g)), x / (1 + np.exp(-g)) * (1 + np.exp(-g)) * (1 / (1 + np.exp(-g))))
    w = rng.normal(size=(12, 8)).astype(np.float32)
    close(B.lm_head(mx.array(x), vocab=10, softcap=3.0, weight=mx.array(w)), 3.0 * np.tanh((x @ w[:10].T) / 3.0), MM)


def test_depth_mix_matches_numpy():
    S, T, D, nq = 3, 2, 8, 2
    st = rng.normal(size=(S, T, D)).astype(np.float32); q = rng.normal(size=(nq, D)).astype(np.float32)
    got = B.depth_mix(*[mx.array(s) for s in st], n_query=nq, eps=1e-6, query=mx.array(q))
    n = rms(st, 1e-6); sc = np.einsum("qd,std->qts", q, n) / np.sqrt(D)
    p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    ref = np.einsum("qts,std->qtd", p, n)
    for i in range(nq):
        close(got[i], ref[i], MM)


@pytest.mark.parametrize("T", [2048, 2304, 4100])
def test_depth_mix_prompt_chunk_fp16_large_states(T):
    """prompt chunks above 2048 rows run the fused fp32 kernel too: fp16 states with |x| ~ 400 overflow fp16 in the stacked einsum path (x * x > 65504 -> nan)"""
    mx.set_default_device(mx.gpu)                      # the fused kernel is Metal only (the module default here is mx.cpu; conftest restores it)
    S, D, nq = 4, 64, 3
    st = (rng.normal(size=(S, T, D)) * 400.0).astype(np.float16); q = rng.normal(size=(nq, D)).astype(np.float32)
    got = B.depth_mix(*[mx.array(s) for s in st], n_query=nq, eps=1e-6, query=mx.array(q))
    s64 = st.astype(np.float64); n = rms(s64, 1e-6); sc = np.einsum("qd,std->qts", q.astype(np.float64), n) / np.sqrt(D)
    p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    ref = np.einsum("qts,std->qtd", p, n)
    for i in range(nq):
        assert np.isfinite(np.array(got[i])).all()
        close(got[i], ref[i], 2e-3)


@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_chunking_equals_one_shot(dynamic):
    k, heads, C, T = 3, 2, 8, 5
    x = rng.normal(size=(T, C)).astype(np.float32); taps = rng.normal(size=(C, k)).astype(np.float32); dyn = rng.normal(size=(T, heads * k)).astype(np.float32)
    def run(chunks):
        st = {"spec": {"channels": C}}; outs = []; i = 0
        for n in chunks:
            outs.append(np.array(B.short_conv(mx.array(x[i:i + n]), *( [mx.array(dyn[i:i + n])] if dynamic else []), k=k, channels=C, dynamic=dynamic, off=0, heads=heads, taps=mx.array(taps), state=st)))
            i += n
        return np.concatenate(outs)
    np.testing.assert_allclose(run([5]), run([2, 3]), atol=1e-5)
    np.testing.assert_allclose(run([5]), run([1, 1, 1, 1, 1]), atol=1e-5)


def test_head_norm_clip_and_pos_scale():
    x = rng.normal(size=(3, 16)).astype(np.float32) * 4; sc = rng.normal(size=4).astype(np.float32)
    got = B.head_norm_clip(mx.array(x), heads=4, dim=4, mode="scale_l2clip", clip=1.5, scale=mx.array(sc))
    v = x.reshape(3, 4, 4) * sc; n = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6
    close(got, v * np.clip(1.5 / n, 0, 1))
    pos = np.array([0, 10, 1000]); y = rng.normal(size=(3, 2, 4)).astype(np.float32)
    tau = (1 + 0.3 * np.log(np.maximum((pos + 1) / 8.0, 1.0)))[:, None, None]
    close(B.pos_scale(mx.array(y), mx.array(pos), alpha=0.3, floor=8.0), y * tau)
    R = rng.normal(size=(3, 2, 4)).astype(np.float32); T = rng.normal(size=(2, 4, 4)).astype(np.float32) if False else rng.normal(size=(6, 4)).astype(np.float32)
    close(B.rel_bias_table(mx.array(R.reshape(6, 4)), extent=6, table=mx.array(T)), R.reshape(6, 4) @ T.T, MM)
