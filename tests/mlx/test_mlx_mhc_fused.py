"""fused mHC (backends/mlx_mhc_fused: 2 Metal launches per site) vs a float64 numpy oracle and vs the pure-mx core ops on mx.cpu (hc_gates fallback, hc_collapse,
rmsnorm, hc_residual). Tiny shapes plus the ERNIE-5.5 row shape (hc 4, H 4096: fn 1.5 MB); needs the Metal GPU (skipped otherwise)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("no Metal GPU", allow_module_level=True)

from kyojin_core.backends import mlx_mhc_fused as F


def _gates64(x, fn, base, scale, hc, eps, hc_eps, mag, iters, eps_mode):
    T = x.shape[0]
    xf = x.reshape(T, -1).astype(np.float64)
    ms = (xf * xf).mean(-1, keepdims=True)
    fac = 1.0 / np.sqrt(ms + eps) if eps_mode == "inside" else 1.0 / (np.sqrt(ms) + eps)
    m = (xf @ fn.astype(np.float64).T) * fac
    sig = lambda v: 1.0 / (1.0 + np.exp(-v))
    pre = sig(m[:, :hc] * scale[0] + base[:hc]) + hc_eps
    post = mag * sig(m[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    c = (m[:, 2 * hc:] * scale[2] + base[2 * hc:]).reshape(T, hc, hc)
    c = np.exp(c - c.max(-1, keepdims=True))
    c = c / c.sum(-1, keepdims=True) + hc_eps
    c = c / (c.sum(-2, keepdims=True) + hc_eps)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdims=True) + hc_eps)
        c = c / (c.sum(-2, keepdims=True) + hc_eps)
    return pre, post, c


def _case(T, hc, H, seed=0):
    r = np.random.default_rng(seed)
    M = (2 + hc) * hc
    x = r.standard_normal((T, hc, H)).astype(np.float32)
    fn = (r.standard_normal((M, hc * H)) / np.sqrt(hc * H)).astype(np.float32)
    base = (0.1 * r.standard_normal(M)).astype(np.float32)
    scale = np.array([0.9, 1.1, 1.3], np.float32)
    return x, fn, base, scale


KW = dict(eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20)


@pytest.mark.parametrize("T,hc,H", [(1, 4, 256), (3, 4, 256), (1, 4, 4096), (2, 2, 512), (1, 8, 128)])
@pytest.mark.parametrize("eps_mode", ["inside", "outside_sqrt"])
def test_gates_vs_f64(T, hc, H, eps_mode):
    x, fn, base, scale = _case(T, hc, H)
    pre, post, comb = F.hc_gates(mx.array(x), mx.array(fn), mx.array(base), mx.array(scale), hc=hc, eps_mode=eps_mode, **KW)
    rp, rq, rc = _gates64(x, fn, base, scale, hc, KW["eps"], KW["hc_eps"], KW["magnitude"], KW["iters"], eps_mode)
    for a, b in ((pre, rp), (post, rq), (comb, rc)):
        np.testing.assert_allclose(np.array(a), b, rtol=2e-5, atol=2e-6)


def _core_ref(xm, fnm, bm, sm, nw, hc, eps_mode, dev):
    """the graph's own ops (pure mx, fallback form) on `dev`: hc_gates -> hc_collapse -> rmsnorm"""
    from kyojin_core.backends.mlx import MLXBackend
    be = MLXBackend()
    old_dev = mx.default_device()
    mx.set_default_device(dev)                                # the Metal gates only run under the gpu default device
    with mx.stream(dev):
        try:
            pre, post, comb = be.hc_gates(xm, hc=hc, fn=fnm, base=bm, scale=sm, eps_mode=eps_mode, **KW)
        finally:
            mx.set_default_device(old_dev)
        col = be.hc_collapse(xm, pre, hc=hc)
        y = be.rmsnorm(col, eps=1e-6, weight=nw)
        mx.eval(pre, post, comb, col, y)
    return pre, post, comb, col, y


@pytest.mark.parametrize("dt", ["float32", "bfloat16"])
@pytest.mark.parametrize("T,H", [(1, 4096), (3, 256)])
def test_pre_collapse_norm_vs_core_ops(dt, T, H):
    hc = 4
    x, fn, base, scale = _case(T, hc, H, seed=5)
    dtype = getattr(mx, dt)
    xm = mx.array(x).astype(dtype)
    fnm, bm, sm = mx.array(fn), mx.array(base), mx.array(scale)
    nw = (1.0 + 0.1 * mx.array(np.random.default_rng(9).standard_normal(H).astype(np.float32))).astype(dtype)
    pre, post, comb, col, y = _core_ref(xm, fnm, bm, sm, nw, hc, "outside_sqrt", mx.cpu)
    y0, p0, q0, c0 = F.hc_pre(xm, fnm, bm, sm, hc=hc, eps_mode="outside_sqrt", norm_w=nw, norm_eps=1e-6, **KW)
    tol = dict(rtol=2e-5, atol=2e-6) if dt == "float32" else dict(rtol=2e-2, atol=2e-2)
    for a, b in ((p0, pre), (q0, post), (c0, comb)):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=2e-5, atol=2e-6)
    assert y0.dtype == dtype and y0.shape == (T, H)
    np.testing.assert_allclose(np.array(y0.astype(mx.float32)), np.array(y.astype(mx.float32)), **tol)
    yc, *_ = F.hc_pre(xm, fnm, bm, sm, hc=hc, eps_mode="outside_sqrt", **KW)                       # collapse only (no norm)
    np.testing.assert_allclose(np.array(yc.astype(mx.float32)), np.array(col.astype(mx.float32)), **tol)


@pytest.mark.parametrize("T,H", [(1, 4096), (2, 256)])
def test_residual_pre_vs_core_ops(T, H):
    hc = 4
    r = np.random.default_rng(11)
    x, fn, base, scale = _case(T, hc, H, seed=7)
    out0 = r.standard_normal((T, H)).astype(np.float32)
    post0 = (2.0 / (1.0 + np.exp(-r.standard_normal((T, hc))))).astype(np.float32)
    comb0 = np.abs(r.standard_normal((T, hc, hc))).astype(np.float32)
    comb0 /= comb0.sum(-1, keepdims=True)
    from kyojin_core.backends.mlx import MLXBackend
    be = MLXBackend()
    xm, fnm, bm, sm = mx.array(x), mx.array(fn), mx.array(base), mx.array(scale)
    nw = mx.ones((H,), mx.float32)
    with mx.stream(mx.cpu):
        s_ref = be.hc_residual(xm, mx.array(post0), mx.array(out0), mx.array(comb0))
        mx.eval(s_ref)
    pre, post, comb, col, y = _core_ref(s_ref, fnm, bm, sm, nw, hc, "outside_sqrt", mx.cpu)
    s, y0, p0, q0, c0 = F.hc_residual_pre(xm, mx.array(post0), mx.array(out0), mx.array(comb0), fnm, bm, sm, hc=hc, eps_mode="outside_sqrt", norm_w=nw, **KW)
    np.testing.assert_allclose(np.array(s), np.array(s_ref), rtol=1e-5, atol=1e-5)
    for a, b in ((p0, pre), (q0, post), (c0, comb)):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(np.array(y0), np.array(y), rtol=1e-4, atol=1e-5)


def test_compiles_and_chains_lazily():
    """two chained sites under mx.compile, no eval between (the lazy-chain case that NaN'd with the old kernel's cached convert)"""
    hc, H = 4, 512
    x, fn, base, scale = _case(1, hc, H, seed=2)
    xm, fnm, bm, sm = mx.array(x), mx.array(fn), mx.array(base), mx.array(scale)

    def step(a):
        y, pre, post, comb = F.hc_pre(a, fnm, bm, sm, hc=hc, eps_mode="outside_sqrt", **KW)
        s, y2, *_ = F.hc_residual_pre(a, post, y, comb, fnm, bm, sm, hc=hc, eps_mode="outside_sqrt", **KW)
        return s
    f = mx.compile(step)
    a, b = xm, xm
    for _ in range(4):
        a, b = f(a), step(b)
    mx.eval(a, b)
    assert np.isfinite(np.array(a)).all()
    np.testing.assert_allclose(np.array(a), np.array(b), rtol=1e-5, atol=1e-5)


def test_backend_hc_gates_split_mode(monkeypatch):
    """the catalog op hc_gates of the MLX backend runs the split-K kernels and matches the pure-mx form on mx.cpu"""
    from kyojin_core.backends.mlx import MLXBackend
    hc, H = 4, 4096
    x, fn, base, scale = _case(1, hc, H, seed=13)
    xm, fnm, bm, sm = mx.array(x), mx.array(fn), mx.array(base), mx.array(scale)
    be = MLXBackend()
    ref = _core_ref(xm, fnm, bm, sm, mx.ones((H,)), hc, "outside_sqrt", mx.cpu)[:3]
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        out = be.hc_gates(xm, hc=hc, fn=fnm, base=bm, scale=sm, eps_mode="outside_sqrt", **KW)
    finally:
        mx.set_default_device(old)
    for a, b in zip(out, ref):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("dt", ["float32", "bfloat16"])
@pytest.mark.parametrize("T,hc,H", [(1, 4, 5120), (3, 4, 320), (1, 8, 200), (2, 6, 1000)])
def test_residual_pre_ext_vs_core_ops(monkeypatch, dt, T, hc, H):
    """staggered site (pre_in from the previous site): launch A collapses with pre_in, launch B normalises over NB threadgroups;
    vs the core ops on mx.cpu"""
    r = np.random.default_rng(17)
    x, fn, base, scale = _case(T, hc, H, seed=19)
    dtype = getattr(mx, dt)
    out0 = r.standard_normal((T, H)).astype(np.float32)
    post0 = (2.0 / (1.0 + np.exp(-r.standard_normal((T, hc))))).astype(np.float32)
    comb0 = np.abs(r.standard_normal((T, hc, hc))).astype(np.float32)
    comb0 /= comb0.sum(-1, keepdims=True)
    pre_in = (0.2 + np.abs(r.standard_normal((T, hc)))).astype(np.float32)
    from kyojin_core.backends.mlx import MLXBackend
    be = MLXBackend()
    xm, fnm, bm, sm = mx.array(x).astype(dtype), mx.array(fn), mx.array(base), mx.array(scale)
    om, pm, cm, qm = mx.array(out0).astype(dtype), mx.array(post0), mx.array(comb0), mx.array(pre_in)
    nw = (1.0 + 0.1 * mx.array(r.standard_normal(H).astype(np.float32))).astype(dtype)
    with mx.stream(mx.cpu):
        s_ref = be.hc_residual(xm, pm, om, cm)
        mx.eval(s_ref)
    pre, post, comb, _, _ = _core_ref(s_ref, fnm, bm, sm, nw, hc, "inside", mx.cpu)
    with mx.stream(mx.cpu):
        y_ref = be.rmsnorm(be.hc_collapse(s_ref, qm, hc=hc), eps=1e-6, weight=nw)
        mx.eval(y_ref)
    tol = dict(rtol=1e-5, atol=1e-5) if dt == "float32" else dict(rtol=2e-2, atol=2e-2)
    s, y0, p0, q0, c0 = F.hc_residual_pre(xm, pm, om, cm, fnm, bm, sm, hc=hc, eps_mode="inside", norm_w=nw, norm_eps=1e-6, pre_in=qm, **KW)
    assert y0.dtype == dtype and y0.shape == (T, H)
    np.testing.assert_allclose(np.array(s.astype(mx.float32)), np.array(s_ref.astype(mx.float32)).reshape(T, hc, H), **tol)
    for a, b in ((p0, pre), (q0, post), (c0, comb)):
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=2e-5 if dt == "float32" else 2e-3, atol=2e-6 if dt == "float32" else 2e-4)
    np.testing.assert_allclose(np.array(y0.astype(mx.float32)), np.array(y_ref.astype(mx.float32)), **tol)
    y1, p1, q1, c1 = F.hc_pre(s_ref.reshape(T, hc, H), fnm, bm, sm, hc=hc, eps_mode="inside", norm_w=nw, norm_eps=1e-6, pre_in=qm, **KW)   # no residual (first site)
    np.testing.assert_allclose(np.array(y1.astype(mx.float32)), np.array(y_ref.astype(mx.float32)), **tol)
    np.testing.assert_allclose(np.array(c1), np.array(comb), rtol=2e-5 if dt == "float32" else 2e-3, atol=2e-6 if dt == "float32" else 2e-4)
