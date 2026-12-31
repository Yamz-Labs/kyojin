"""portable_hc_residual_core (ONE source: Metal via ext/mlx/gpu_port_glue.hc_residual, CUDA / HIP via ext.portable_hc_residual): the mHC residual
post * out + comb^T x (comb None: x + post * out) vs the maths written out in float64, one rounding to the stream dtype."""
import numpy as np
import pytest

CASES = [("float16", 1, 4, 4096, True), ("float16", 70, 4, 2052, True), ("bfloat16", 9, 4, 130, True), ("float32", 5, 2, 257, True),
         ("float16", 6, 4, 4096, False), ("bfloat16", 33, 8, 515, False), ("float32", 3, 4, 100, False)]


def _data(R, hc, D):
    g = np.random.default_rng(5)
    return (g.standard_normal((R, hc, D)).astype(np.float32), g.random((R, hc)).astype(np.float32), g.standard_normal((R, D)).astype(np.float32),
            g.random((R, hc, hc)).astype(np.float32))


def _ref(x, post, out, comb):
    x, post, out = x.astype(np.float64), post.astype(np.float64), out.astype(np.float64)
    s = np.einsum("tij,tid->tjd", comb.astype(np.float64), x) if comb is not None else x
    return post[:, :, None] * out[:, None, :] + s


@pytest.mark.parametrize("dt,R,hc,D,has_comb", CASES)
def test_metal_matches_contract(dt, R, hc, D, has_comb):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal")
    from kyojin_core.ext.mlx import gpu_port_glue as G
    x, post, out, comb = _data(R, hc, D)
    mdt = getattr(mx, dt)
    xm, om = mx.array(x).astype(mdt), mx.array(out).astype(mdt)
    y = G.hc_residual(xm, mx.array(post), om, mx.array(comb) if has_comb else None)
    mx.eval(y)
    assert y.dtype == mdt and y.shape == (R, hc, D)
    ref = _ref(np.array(xm.astype(mx.float32)), post, np.array(om.astype(mx.float32)), comb if has_comb else None)
    tol = {"float16": 2e-3, "bfloat16": 2e-2, "float32": 1e-5}[dt] * max(1.0, float(np.abs(ref).max()))
    assert float(np.abs(np.array(y.astype(mx.float32)) - ref).max()) <= tol


@pytest.mark.parametrize("dt,R,hc,D,has_comb", CASES)
def test_gpu_ext_matches_contract(dt, R, hc, D, has_comb):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no cuda / rocm device")
    from kyojin_core.ext import portable_glue as pg
    if pg._ext_fn("portable_hc_residual") is None:
        pytest.skip("kyojin_ext not built")
    tdt = getattr(torch, dt)
    x, post, out, comb = _data(R, hc, D)
    xt, ot = torch.tensor(x).cuda().to(tdt), torch.tensor(out).cuda().to(tdt)
    y = pg.try_portable_hc_residual(xt, torch.tensor(post).cuda(), ot, torch.tensor(comb).cuda() if has_comb else None)
    assert y is not None and y.dtype == tdt
    ref = _ref(xt.float().cpu().numpy(), post, ot.float().cpu().numpy(), comb if has_comb else None)
    tol = {"float16": 2e-3, "bfloat16": 2e-2, "float32": 1e-5}[dt] * max(1.0, float(np.abs(ref).max()))
    assert float(np.abs(y.float().cpu().numpy() - ref).max()) <= tol


def test_widened_stream_and_fp32_out():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no cuda / rocm device")
    from kyojin_core.ext import portable_glue as pg
    if pg._ext_fn("portable_hc_residual") is None:
        pytest.skip("kyojin_ext not built")
    x, post, out, _ = _data(7, 4, 300)
    xt, ot = torch.tensor(x).cuda().to(torch.bfloat16), torch.tensor(out).cuda()
    y = pg.try_portable_hc_residual(xt, torch.tensor(post).cuda(), ot, None, out_dtype=torch.float32)       # bf16 stream + fp32 post / out -> fp32 stream
    assert y.dtype == torch.float32
    ref = _ref(xt.float().cpu().numpy(), post, out, None)
    assert float(np.abs(y.cpu().numpy() - ref).max()) <= 1e-5 * max(1.0, float(np.abs(ref).max()))
