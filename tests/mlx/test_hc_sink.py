"""ext/mlx/mhc_prefill.sinkhorn: the one-launch prompt hc gates equal the op chain of MlxHcMoeOps.hc_gates."""
import pytest

mx = pytest.importorskip("mlx.core")


def _ops(m, sc, bs, hc_eps, mag, iters, hc=4):
    T = m.shape[0]
    pre = mx.sigmoid(m[:, :hc] * sc[0] + bs[:hc]) + hc_eps
    post = mag * mx.sigmoid(m[:, hc:2 * hc] * sc[1] + bs[hc:2 * hc])
    comb = m[:, 2 * hc:].reshape(T, hc, hc) * sc[2] + bs[2 * hc:].reshape(hc, hc)
    comb = mx.softmax(comb, axis=-1) + hc_eps
    comb = comb / (comb.sum(-2, keepdims=True) + hc_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdims=True) + hc_eps)
        comb = comb / (comb.sum(-2, keepdims=True) + hc_eps)
    return pre, post, comb


@pytest.mark.parametrize("T,iters", [(1, 20), (257, 20), (4096, 3)])
def test_sinkhorn_kernel_matches_ops(T, iters):
    from kyojin_core.ext.mlx import mhc_prefill as MP
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)                  # tests/mlx/conftest.py starts every test on mx.cpu and restores the device after it
    mx.random.seed(3)
    m = mx.random.normal((T, 24)) * 2.0
    sc = mx.array([0.7, 1.3, 0.9], dtype=mx.float32)
    bs = mx.random.normal((24,)) * 0.5
    got = MP.sinkhorn(m, sc, bs, hc_eps=1e-6, magnitude=2.0, iters=iters)
    ref = _ops(m, sc, bs, 1e-6, 2.0, iters)
    for g, r in zip(got, ref):
        assert g.shape == r.shape
        assert float(mx.abs(g - r).max().item()) < 2e-6, float(mx.abs(g - r).max().item())
