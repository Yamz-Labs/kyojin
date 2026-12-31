"""attn_swa_pool_batch (batched decode: N sessions x 1 row in one call) == one attn_swa_pool T=1 call per session: same outputs and the same
states afterwards (ring, compressor buffers, pool, spec record rows), over several steps and positions that cross compression blocks."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_swa_pool import MlxSwaPool  # noqa: E402

H, HD, RD, W, R, D = 4, 32, 16, 8, 4, 48


def _weights(rng):
    f = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32) * 0.2)
    return dict(ckv=f(HD, D), cgate=f(HD, D), cape=f(R, HD), cnorm=mx.array(np.ones(HD, np.float32)), sinks=f(H))


def _kw(w, ratio):
    k = dict(n_head=H, head_dim=HD, rope_dim=RD, window=W, ratio=ratio, eps=1e-6, base=1e4, sinks=w["sinks"])
    if ratio:
        k.update(ckv=w["ckv"], cgate=w["cgate"], cape=w["cape"], cnorm=w["cnorm"])
    return k


def _rows(rng, T):
    f = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32)).astype(mx.float16)
    return f(T, H * HD), f(T, HD), f(T, D)


def _prefilled(be, rng, lens, kw):
    sts = []
    for n in lens:
        st = {}
        if n:
            q, kv, x = _rows(rng, n)
            be.attn_swa_pool(q, kv, x, mx.arange(n, dtype=mx.int32), **kw, state=st)
        else:
            q, kv, x = _rows(rng, 1)                                   # a session one token in
            be.attn_swa_pool(q, kv, x, mx.array([0], dtype=mx.int32), **kw, state=st)
        mx.eval(list(st.values()))
        sts.append(st)
    return sts


@pytest.mark.parametrize("ratio", [R, 0])
@pytest.mark.parametrize("spec", ["0", "1"])
def test_batch_equals_per_session(ratio, spec, monkeypatch):
    monkeypatch.setenv("KYOJIN_MAC_SPEC", spec)
    rng = np.random.default_rng(3)
    be = MlxSwaPool()
    kw = _kw(_weights(rng), ratio)
    lens = [0, 3, 7, 12, 29]
    a = _prefilled(be, np.random.default_rng(4), lens, kw)
    b = [dict(s) for s in a]                                           # values are immutable arrays: a shallow copy is an independent state
    pos = [max(1, n) for n in lens]
    for step in range(6):                                              # crosses ratio boundaries for every session
        q, kv, x = _rows(rng, len(lens))
        p = mx.array(pos, dtype=mx.int32)
        got = be.attn_swa_pool_batch(q, kv, x, p, **kw, states=b, rows=1)
        assert got is not None
        ref = mx.concatenate([be.attn_swa_pool(q[i:i + 1], kv[i:i + 1], x[i:i + 1], p[i:i + 1], **kw, state=a[i]) for i in range(len(lens))])
        assert got.shape == ref.shape and got.dtype == ref.dtype
        np.testing.assert_allclose(np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32)), rtol=2e-3, atol=2e-3)
        for sa, sb in zip(a, b):
            assert sorted(sa) == sorted(sb)
            for k in sa:
                np.testing.assert_allclose(np.array(sb[k]), np.array(sa[k]), rtol=1e-4, atol=1e-4, err_msg=f"state {k} step {step}")
        pos = [v + 1 for v in pos]


def test_declines_what_it_does_not_handle(monkeypatch):
    rng = np.random.default_rng(5)
    be = MlxSwaPool()
    kw = _kw(_weights(rng), R)
    sts = _prefilled(be, rng, [3, 5], kw)
    q, kv, x = _rows(rng, 2)
    p = mx.array([3, 5], dtype=mx.int32)
    assert be.attn_swa_pool_batch(q, kv, x, p, **kw, states=sts, rows=2) is None             # verify rows
    assert be.attn_swa_pool_batch(q[:1], kv[:1], x[:1], p[:1], **kw, states=sts[:1], rows=1) is None   # one session
    assert be.attn_swa_pool_batch(q, kv, x, p, **kw, states=[sts[0], {}], rows=1) is None    # fresh state


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")
@pytest.mark.parametrize("dims", [(H, HD, RD, W, R, D), (64, 512, 64, 128, 128, 4096)])
def test_gpu_bitwise_per_session(dims, monkeypatch):
    """on the GPU the batched step must be the T=1 step bit for bit: an fp32 GEMM over the N rows (M = N) is not exact there (2.9e-3), so the
    compressor projections must stay GEMV-shaped"""
    import sys
    me = sys.modules[__name__]
    for k, v in zip(("H", "HD", "RD", "W", "R", "D"), dims):
        monkeypatch.setattr(me, k, v)
    with mx.stream(mx.gpu):
        rng = np.random.default_rng(3)
        be = MlxSwaPool()
        kw = _kw(_weights(rng), me.R)
        lens = [0, 3, 7, 12, 29] if dims[0] == H else [130, 255, 300]
        a = _prefilled(be, np.random.default_rng(4), lens, kw)
        b = [dict(s) for s in a]
        pos = [max(1, n) for n in lens]
        for _ in range(5):
            q, kv, x = _rows(rng, len(lens))
            p = mx.array(pos, dtype=mx.int32)
            got = be.attn_swa_pool_batch(q, kv, x, p, **kw, states=b, rows=1)
            ref = mx.concatenate([be.attn_swa_pool(q[i:i + 1], kv[i:i + 1], x[i:i + 1], p[i:i + 1], **kw, state=a[i]) for i in range(len(lens))])
            assert mx.array_equal(got, ref).item()
            for sa, sb in zip(a, b):
                assert all(mx.array_equal(sa[k], sb[k]).item() for k in sa)
            pos = [v + 1 for v in pos]
