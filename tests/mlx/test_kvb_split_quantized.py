"""_split_kv_b on a stored-format kv_b (affine8 dict here): equals the split of its dequantized dense matrix (CPU)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)


def test_split_kv_b_of_a_quantized_weight():
    from kyojin_core.backends.mlx import MLXBackend
    H, R, nope, vd = 2, 64, 8, 16
    mx.random.seed(0)
    w = (mx.random.normal((H * (nope + vd), R)) * 0.1).astype(mx.float32)
    q, sc, bi = mx.quantize(w, group_size=64, bits=8)
    qd = {"fmt": "affine8", "w": q, "scales": sc, "biases": bi, "group_size": 64}
    dense = mx.dequantize(q, sc, bi, group_size=64, bits=8)
    be = MLXBackend()
    kb, vb = be._split_kv_b(qd, H, R, nope)
    kb0, vb0 = be._split_kv_b(dense, H, R, nope)
    assert kb.shape == (H, R, nope) and vb.shape == (H, vd, R)
    np.testing.assert_allclose(np.asarray(kb), np.asarray(kb0), atol=2e-3)
    np.testing.assert_allclose(np.asarray(vb), np.asarray(vb0), atol=2e-3)


def test_split_kv_b_cache_hits_for_a_stored_format_weight():
    """the cache is keyed by the weight object the graph holds: a second call with the same dict adds no entry (the dense copy used to be the key: +190 MiB per GLM spec round)"""
    from kyojin_core.backends.mlx import MLXBackend
    H, R, nope, vd = 2, 64, 8, 16
    w = (mx.random.normal((H * (nope + vd), R)) * 0.1).astype(mx.float32)
    q, sc, bi = mx.quantize(w, group_size=64, bits=8)
    qd = {"fmt": "affine8", "w": q, "scales": sc, "biases": bi, "group_size": 64}
    be = MLXBackend()
    a = be._split_kv_b(qd, H, R, nope)
    b = be._split_kv_b(qd, H, R, nope)
    assert len(be._kvb_split) == 1 and a[0] is b[0]
