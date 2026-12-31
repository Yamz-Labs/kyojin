"""fuse_router.route_gemm (KYOJIN_PF_ROUTE_GEMM): prompt-chunk router logits from one fp32 GEMM, same selection as the rowdot reference."""
import pytest

mx = pytest.importorskip("mlx.core")


def test_route_gemm_matches_rowdot_route():
    from kyojin_core.ext.mlx import fuse_router as FR
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    mx.random.seed(0)
    R, K, E, top_k = 600, 512, 64, 6
    x = (mx.random.normal((R, K)) * 0.5).astype(mx.float16)
    w = mx.random.normal((E, K)).astype(mx.float32) * 0.05
    b = mx.random.normal((E,)).astype(mx.float32) * 0.1
    prev = FR.PF_GEMM_MIN
    try:
        FR.PF_GEMM_MIN = 0
        assert not FR.route_gemm_ok(x, w)
        FR.PF_GEMM_MIN = 64
        assert FR.route_gemm_ok(x, w) and not FR.route_gemm_ok(x[:8], w)
    finally:
        FR.PF_GEMM_MIN = prev
    i0, w0 = FR.route_ref(x, w, b, top_k, True, 2.5)
    i1, w1 = FR.route_gemm(x, w, b, top_k, True, 2.5)
    mx.eval(i0, w0, i1, w1)
    assert i1.shape == (R, top_k) and w1.shape == (R, top_k)
    same = (mx.sort(i0, axis=-1) == mx.sort(i1, axis=-1)).all(axis=-1)
    assert float(same.astype(mx.float32).mean().item()) > 0.99            # ties near the k-th score may swap (reduction order)
    rows = mx.array([i for i, s in enumerate(same.tolist()) if s])
    assert float(mx.abs(mx.sort(w0[rows], -1) - mx.sort(w1[rows], -1)).max().item()) < 1e-4
