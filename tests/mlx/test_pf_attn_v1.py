"""Window-only prompt layers (backends/mlx_mla_dsa.py, no switch): a window-only prompt layer runs attn_prefill.sparse_attention with an empty pool; it must match the dense
masked SDPA it replaces, and its pieces (chunks=True) must be the same rows."""
import pytest

mx = pytest.importorskip("mlx.core")


def _ref(q, win, W, scale, sinks):
    T, Tw = q.shape[2], win.shape[1]
    i = mx.arange(T)[:, None] + (Tw - T)
    j = mx.arange(Tw)[None, :]
    mask = (j <= i) & (j > i - W)
    kv = win[:, None]
    return mx.fast.scaled_dot_product_attention(q, kv, kv, scale=scale, mask=mask, sinks=sinks.astype(q.dtype))


@pytest.mark.parametrize("T", [256, 1024])
def test_window_only_sparse_matches_sdpa(T):
    from kyojin_core.ext.mlx import attn_prefill as ap
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)                  # tests/mlx/conftest.py starts every test on mx.cpu and restores the device after it
    mx.random.seed(1)
    H, D, W = 64, 512, 128
    q = (mx.random.normal((1, H, T, D)) * 0.3).astype(mx.float16)
    win = (mx.random.normal((1, T, D)) * 0.3).astype(mx.float16)
    sinks = mx.random.normal((H,)).astype(mx.float32)
    if not ap.supported(q, win, win):
        pytest.skip("prefill attention kernel not available here")
    scale = D ** -0.5
    out = ap.sparse_attention(q, win, win[:, :1], mx.zeros((1, T, 0), dtype=mx.int32), scale, sinks, W)
    ref = _ref(q, win, W, scale, sinks)
    assert out.shape == ref.shape
    assert float(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)).max().item()) < 2e-2
    parts = ap.sparse_attention(q, win, win[:, :1], mx.zeros((1, T, 0), dtype=mx.int32), scale, sinks, W, chunks=True)
    if isinstance(parts, list):
        cat = mx.concatenate(parts, axis=1)[None]
        assert float(mx.abs(cat.astype(mx.float32) - out.astype(mx.float32)).max().item()) == 0.0
