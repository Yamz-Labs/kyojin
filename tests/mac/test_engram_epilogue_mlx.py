"""engram_epilogue (portable core on Metal) == the mx op chain it replaced (mx.fast.rms_norm / sigmoid / broadcast), tiny tensors."""
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal GPU")


def _chain(x, kvv, kb, gate, hcs, pg, live, eps):
    T, hc, D = x.shape
    key, value = kvv[:, :hc] + kb[:hc], kvv[:, hc] + kb[hc]
    xf = x.astype(mx.float32)
    dot = (mx.fast.rms_norm(xf, None, eps) * mx.fast.rms_norm(key, None, eps) * gate).sum(-1) * D ** -0.5
    mag = mx.sqrt(mx.maximum(mx.abs(dot), 1e-6))
    g = mx.sigmoid(mag * (1.0 - 2.0 * (-dot > 0).astype(mx.float32)))
    delta = (mx.fast.rms_norm(value, None, eps) * pg)[:, None, :] * (g[:, :, None] + hcs)
    return (xf + delta * live[:, None, None]).astype(x.dtype)


@pytest.mark.parametrize("dt", [mx.float32, mx.float16, mx.bfloat16])
@pytest.mark.parametrize("T,hc,D", [(1, 4, 256), (5, 3, 1000)])
def test_matches_the_mx_chain(dt, T, hc, D):
    from kyojin_core.ext.mlx.gpu_port_glue import engram_epilogue
    mx.random.seed(3)
    x = (mx.random.normal((T, hc, D)) * 2).astype(dt)
    kvv = mx.random.normal((T, hc + 1, D)) * 0.7
    kb, gate, hcs, pg = mx.random.normal((hc + 1, D)) * 0.1, mx.random.normal((hc, D)), mx.random.normal((hc, D)) * 0.5, mx.random.normal((D,))
    live = (mx.random.uniform(shape=(T,)) > 0.3).astype(mx.float32)
    out, ref = engram_epilogue(x, kvv, kb, gate, hcs, pg, live, 1.1920929e-07), _chain(x, kvv, kb, gate, hcs, pg, live, 1.1920929e-07)
    assert out.dtype == dt
    tol = {mx.float32: 2e-5, mx.float16: 4e-3, mx.bfloat16: 3e-2}[dt]
    assert float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))) <= tol * max(1.0, float(mx.max(mx.abs(ref.astype(mx.float32)))))
