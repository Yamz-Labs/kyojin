"""Prompt-chunk mHC seam (graph/hc_fused hc_residual -> ext/mlx/gpu_port_glue.hc_residual, hc_collapse): the one-pass Metal residual and the unrolled collapse
equal the mx reference forms (fp32 math, stream dtype out)."""
import pytest

mx = pytest.importorskip("mlx.core")


def _res_ref(x, post, out, comb):
    f = lambda a: a.astype(mx.float32)
    return (f(post)[:, :, None] * f(out)[:, None, :] + (f(comb)[:, :, :, None] * f(x)[:, :, None, :]).sum(1)).astype(x.dtype)


def _inputs(T, hc, H, dt, seed=5):
    mx.random.seed(seed)
    x = (mx.random.normal((T, hc, H)) * 2).astype(dt)
    post = mx.random.uniform(0, 2, (T, hc))
    out = mx.random.normal((T, H)).astype(dt)
    comb = mx.softmax(mx.random.normal((T, hc, hc)), axis=-1)
    return x, post, out, comb


@pytest.mark.parametrize("T,hc,H,dt", [(64, 4, 4096, "float16"), (257, 4, 256, "bfloat16"), (100, 2, 128, "float32"), (65, 3, 512, "float16")])
def test_res_kernel_matches_ref(T, hc, H, dt):
    from kyojin_core.ext.mlx import gpu_port_glue as GP
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    x, post, out, comb = _inputs(T, hc, H, getattr(mx, dt))
    assert GP.LAUNCH.picks("hc_residual", x, comb)
    got = GP.hc_residual(x, post, out, comb)
    ref = _res_ref(x, post, out, comb)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    d = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
    tol = mx.abs(ref.astype(mx.float32)) * (2 ** -7 if dt == "bfloat16" else 2 ** -10) + 1e-5      # <= 1 ulp of the stream dtype (summation order)
    assert bool(mx.all(d <= tol).item()), float(d.max().item())
    assert float(d.mean().item()) < 1e-3 * float(mx.abs(ref.astype(mx.float32)).mean().item())


def test_res_gate():
    from kyojin_core.ext.mlx import gpu_port_glue as GP
    x, post, out, comb = _inputs(64, 4, 128, mx.float16)
    ok = mx.metal.is_available()
    if ok:
        mx.set_default_device(mx.gpu)
    assert GP.LAUNCH.picks("hc_residual", x, comb) == ok
    assert not GP.LAUNCH.picks("hc_residual", x[:63], comb[:63])                     # decode / short chunks keep the mx form
    assert GP.LAUNCH.picks("hc_residual", x[:3], None) == ok                             # no comb: any row count
    assert not GP.LAUNCH.picks("hc_residual", x[:, :, :126], comb)                    # H % 4


def test_backend_residual_and_collapse():
    from kyojin_core.backends.mlx import MLXBackend
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    be = MLXBackend()
    x, post, out, comb = _inputs(128, 4, 512, mx.float16)
    s = be.hc_residual(x, post, out, comb)
    d = mx.abs(s.astype(mx.float32) - _res_ref(x, post, out, comb).astype(mx.float32))
    assert float(d.max().item()) <= 2 ** -10 * float(mx.abs(s.astype(mx.float32)).max().item()) + 1e-5
    pre = mx.random.uniform(0, 1, (128, 4))
    got = be.hc_collapse(x, pre, hc=4)
    ref = (x.astype(mx.float32) * pre[:, :, None]).sum(1).astype(x.dtype)
    assert got.dtype == x.dtype and bool(mx.array_equal(got, ref).item())
