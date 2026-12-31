import numpy as np, pytest
mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_gemv32 import group_gemv_f32acc, supported
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights import fp8_block


@pytest.mark.parametrize("T,G,R,K,dt", [(1, 4, 8, 64, "bfloat16"), (3, 2, 5, 70, "bfloat16"), (8, 8, 16, 129, "float16"), (11, 2, 4, 32, "bfloat16")])
def test_matches_fp32_einsum(T, G, R, K, dt):
    rng = np.random.default_rng(0)
    w = mx.array(rng.standard_normal((G * R, K)).astype(np.float32)).astype(getattr(mx, dt))
    x = mx.array(rng.standard_normal((T, G * K)).astype(np.float32))
    assert supported(x, w, G)
    got = group_gemv_f32acc(x, w, G)
    mx.eval(got)
    assert got.dtype == mx.float32
    xn, wn = np.array(x, dtype=np.float64).reshape(T, G, K), np.array(w.astype(mx.float32), dtype=np.float64).reshape(G, R, K)
    ref = np.einsum("tgk,grk->tgr", xn, wn).reshape(T, G * R)                      # float64 oracle (mx fp32 einsum itself is not exact on this GPU)
    np.testing.assert_allclose(np.array(got), ref, rtol=1e-5, atol=1e-4)


def test_real_ogroup_shape_and_row_independence():
    rng = np.random.default_rng(3)
    G, R, K = 8, 1024, 4096
    w = mx.array((rng.standard_normal((G * R, K)) * 0.02).astype(np.float32)).astype(mx.bfloat16)
    x = mx.array(rng.standard_normal((4, G * K)).astype(np.float32))
    full = group_gemv_f32acc(x, w, G); one = group_gemv_f32acc(x[2:3], w, G); mx.eval(full, one)
    ref = np.einsum("tgk,grk->tgr", np.array(x, dtype=np.float64).reshape(4, G, K), np.array(w.astype(mx.float32), dtype=np.float64).reshape(G, R, K)).reshape(4, G * R)
    assert np.abs(np.array(full) - ref).max() / np.abs(ref).max() < 1e-6          # float64 oracle (default einsum: 4e-4)
    assert np.array_equal(np.array(full)[2], np.array(one)[0])                      # batch invariant: a row does not depend on T


# ---- block-scaled fp8 weight read in place (group_gemv_fp8blk): GPU only
def _gpu():
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    return prev


def _fp8_case(T, G, R, K, seed):
    from kyojin_core.ext.mlx.foreign_metal import E4M3_TABLE
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, size=(G * R, K), dtype=np.uint8)
    w[(w & 127) == 127] = 0x38                                           # no NaN codes in a checkpoint
    sc = (rng.random((G * R // 128, K // 128)) * 0.02 + 0.001).astype(np.float32)
    x = rng.standard_normal((T, G * K)).astype(np.float32)
    wf = np.array(E4M3_TABLE, np.float64)[w] * np.repeat(np.repeat(sc.astype(np.float64), 128, 0), 128, 1)
    ref = np.einsum("tgk,grk->tgr", x.astype(np.float64).reshape(T, G, K), wf.reshape(G, R, K)).reshape(T, G * R)
    return mx.array(x), mx.array(w), mx.array(sc), ref


@pytest.mark.parametrize("T,G,R,K", [(1, 8, 1024, 4096), (4, 2, 128, 256), (8, 1, 256, 128), (3, 4, 128, 640), (2, 2, 132 * 0 + 128, 384)])
@pytest.mark.parametrize("nr,un", [(4, 2), (4, 1), (4, 4)])
def test_fp8blk_matches_float64_row_independent_and_dequant(T, G, R, K, nr, un):
    from kyojin_core.backends.mlx_gemv32 import group_gemv_fp8blk, TMAX
    prev = _gpu()
    try:
        x, w, sc, ref = _fp8_case(T, G, R, K, T * 31 + K)
        assert fp8_block.shape_ok(get_ops('mlx'), x, w, sc, G, TMAX)
        got = group_gemv_fp8blk(x, w, sc, G, nr=nr, un=un)
        one = group_gemv_fp8blk(x[T - 1:T], w, sc, G, nr=nr, un=un)
        wd = fp8_block.dequant(get_ops('mlx'), w, sc)
        mx.eval(got, one, wd)
        assert np.abs(np.array(got) - ref).max() / np.abs(ref).max() < 1e-6
        assert np.array_equal(np.array(got)[T - 1], np.array(one)[0])                      # bits do not depend on T
        refw = np.einsum("tgk,grk->tgr", np.array(x, np.float64).reshape(T, G, K), np.array(wd, np.float64).reshape(G, R, K)).reshape(T, G * R)
        assert np.abs(refw - ref).max() / np.abs(ref).max() < 1e-6                         # the widened copy is the same weight
    finally:
        mx.set_default_device(prev)


def test_fp8blk_gates():
    from kyojin_core.backends.mlx_gemv32 import TMAX
    x = mx.zeros((1, 8 * 256), mx.float32)
    w = mx.zeros((8 * 128, 256), mx.uint8)
    s = mx.zeros((8, 2), mx.float32)
    assert fp8_block.shape_ok(get_ops('mlx'), x, w, s, 8, TMAX)
    assert not fp8_block.shape_ok(get_ops('mlx'), x.astype(mx.float16), w, s, 8, TMAX) and not fp8_block.shape_ok(get_ops('mlx'), x, w.astype(mx.int8), s, 8, TMAX) and not fp8_block.shape_ok(get_ops('mlx'), x, w, s[:, :1], 8, TMAX)
    assert not fp8_block.shape_ok(get_ops('mlx'), mx.zeros((9, 8 * 256), mx.float32), w, s, 8, TMAX)


def test_fp8block_weight_group_linear_kernel_wide_and_loader(monkeypatch):
    from kyojin_core.backends.mlx_weights import MlxWeightBinding
    from kyojin_core.backends.mlx_gemv32 import group_linear_fp8
    from kyojin_core.backends.mlx_hc_streams import MlxHcStreams  # noqa: F401  (the class that owns group_linear)
    prev = _gpu()
    try:
        G, R, K = 2, 128, 256
        for T in (1, 5, 11):                                                    # kernel rows, kernel rows, widened prefill rows
            x, w, sc, ref = _fp8_case(T, G, R, K, 100 + T)
            fw = fp8_block.Fp8BlockWeight(get_ops('mlx'), w, sc)
            assert fw.shape == (G * R, K) and fw.dtype == mx.uint8
            got = group_linear_fp8(x, fw, G)
            mx.eval(got)
            assert np.abs(np.array(got) - ref).max() / np.abs(ref).max() < (1e-6 if T <= 8 else 5e-3)      # rows above TMAX: the GPU fp32 einsum (~1e-3), as before this change
        from kyojin_core.weights.hc_hybrid_hf import HcHybridWeights, binding_of

        class _Src:
            def u8(self, k):
                return np.array(w)

            def raw(self, k):
                class _T:
                    def float(s):
                        class _N:
                            def numpy(s2):
                                return np.array(sc)
                        return _N()
                return _T()
        hw = HcHybridWeights.__new__(HcHybridWeights)
        hw.src, hw.backend, hw.keep_native, hw.dtype = _Src(), "mlx", False, None
        hw.fw = binding_of("mlx")
        assert isinstance(hw.fw, MlxWeightBinding)
        o = hw._f8("model.layers.0.self_attn.linear_o_group_proj")
        assert isinstance(o, fp8_block.Fp8BlockWeight) and np.array_equal(np.array(o.w8), np.array(w))
    finally:
        mx.set_default_device(prev)
