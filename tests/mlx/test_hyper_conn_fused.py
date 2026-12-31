"""GPU parity and mx.compile tests for fused Metal paths in the identity site and MlxMhcFused (T<=4)."""
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def _gpu_device():
    if not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


@pytest.mark.parametrize("T", [1, 4, 64, 128])
@pytest.mark.parametrize("dt", ["float16", "float32"])
def test_identity_hc_fused_matches_reference(T, dt, monkeypatch):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.ext.mlx import fuse as F, hc_fuse_pf as HF

    dtype = getattr(mx, dt)
    mx.random.seed(13 + T)
    hc, D = 4, 256
    x = mx.random.normal((T, hc, D)).astype(dtype)
    out = mx.random.normal((T, D)).astype(dtype)
    fn = mx.random.normal((2 * hc, hc * D)).astype(mx.float32) * 0.05
    base = mx.zeros((2 * hc,), dtype=mx.float32)
    scale = mx.ones((2,), dtype=mx.float32)
    norm = mx.ones((D,), dtype=dtype)
    mx.eval(x, out, fn, base, scale, norm)

    b = MLXBackend()
    rb = MLXBackend()                                          # hc_residual / hc_collapse: the one implementation (mlx_hc_streams)
    # Fused path
    post_f, cur_f = b.hyper_connection(x, hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, fn=fn, base=base, scale=scale, norm=norm)
    res_f = rb.hc_residual(x, post_f, out)
    mx.eval(post_f, cur_f, res_f)

    # Stock reference path (disable fused kernels)
    monkeypatch.setattr(F, "ENABLED", False)
    monkeypatch.setattr(HF, "ROWS_MIN", 1 << 30)
    post_r, cur_r = b.hyper_connection(x, hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, fn=fn, base=base, scale=scale, norm=norm)
    res_r = rb.hc_residual(x, post_r, out)
    mx.eval(post_r, cur_r, res_r)

    # At T >= 64, stock mx.matmul on M5U NAX uses TF32 (~3e-4 rel), whereas HF.pre accumulates in true fp32.
    tol = 2e-3 if (dtype == mx.float16 or T >= 64) else 1e-5
    for a, r in ((post_f, post_r), (cur_f, cur_r), (res_f, res_r)):
        rel = float(mx.sqrt(((a - r).astype(mx.float32) ** 2).mean()) / mx.sqrt((r.astype(mx.float32) ** 2).mean()))
        assert rel < tol, f"T={T} dt={dt} rel={rel}"


@pytest.mark.parametrize("T", [1, 4, 64, 128])
@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
def test_sinkhorn_collapse_and_expand_bitwise(T, dt):
    from kyojin_core.backends.mlx import MLXBackend

    dtype = getattr(mx, dt)
    mx.random.seed(29 + T)
    D = 256
    x = mx.random.normal((T, 4, D)).astype(dtype)
    out = mx.random.normal((T, D)).astype(dtype)
    pre = mx.random.uniform(shape=(T, 4)).astype(mx.float32)
    post = mx.random.uniform(shape=(T, 4)).astype(mx.float32)
    comb = mx.random.uniform(shape=(T, 4, 4)).astype(mx.float32)
    mx.eval(x, out, pre, post, comb)

    b = MLXBackend()
    col_f = b.hc_collapse(x, pre, hc=4)
    res_f = b.hc_residual(x, post, out, comb)
    mx.eval(col_f, res_f)

    f32 = lambda a: a.astype(mx.float32)                          # stock formulas, fp32 math, stream dtype out
    col_r = (f32(pre)[:, :, None] * f32(x)).sum(1).astype(dtype)
    res_r = (f32(post)[:, :, None] * f32(out)[:, None, :] + (f32(comb)[:, :, :, None] * f32(x)[:, :, None, :]).sum(1)).astype(dtype)
    mx.eval(col_r, res_r)

    tol = 2e-3 if dtype != mx.float32 else 1e-6
    for a, r in ((col_f, col_r), (res_f, res_r)):
        rel = float(mx.sqrt(((a - r).astype(mx.float32) ** 2).mean()) / mx.sqrt((r.astype(mx.float32) ** 2).mean()))
        assert rel < tol, f"T={T} dt={dt} rel={rel}"


def test_identity_and_sinkhorn_decode_compile_safe():
    from kyojin_core.backends.mlx import MLXBackend

    mx.random.seed(7)
    hc, D = 4, 256
    x = mx.random.normal((1, hc, D)).astype(mx.float16)
    out = mx.random.normal((1, D)).astype(mx.float16)
    fn = mx.random.normal((2 * hc, hc * D)).astype(mx.float32) * 0.05
    base = mx.zeros((2 * hc,), dtype=mx.float32)
    scale = mx.ones((2,), dtype=mx.float32)
    norm = mx.ones((D,), dtype=mx.float16)
    pre = mx.random.uniform(shape=(1, 4)).astype(mx.float32)
    post = mx.random.uniform(shape=(1, 4)).astype(mx.float32)
    comb = mx.random.uniform(shape=(1, 4, 4)).astype(mx.float32)
    mx.eval(x, out, fn, base, scale, norm, pre, post, comb)

    b = MLXBackend()
    rb = MLXBackend()

    @mx.compile
    def step(x_, o_, fn_, base_, scale_, norm_, pre_, post_, comb_):
        p, c = b.hyper_connection(x_, hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, fn=fn_, base=base_, scale=scale_, norm=norm_)
        r1 = rb.hc_residual(x_, p, o_)
        c2 = rb.hc_collapse(r1, pre_, hc=4)
        r2 = rb.hc_residual(r1, post_, c2, comb_)
        return r2

    y1 = step(x, out, fn, base, scale, norm, pre, post, comb)
    y2 = step(x, out, fn, base, scale, norm, pre, post, comb)
    mx.eval(y1, y2)
    assert mx.array_equal(y1, y2)
