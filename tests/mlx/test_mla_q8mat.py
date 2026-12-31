"""GGUF Q8_0 MLA absorb weights (k_b / v_b) bound as Q8Mat (MLX affine 8-bit g32): the dequant is bitwise the dense fp32 binder's tensor, the absorb product
matches the fp32 product at fp32 accumulation-order noise, and the binder picks the role names only."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_mla import Q8Mat, _absorb  # noqa: E402
from kyojin_core.weights.pack_descriptor import mla_absorb_role as _mla_absorb_role  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal quantized_matmul")


def _q8_0_bytes(rows, K, rng):
    """random GGUF Q8_0 rows: per block of 32 one fp16 d then 32 int8 (the full int8 range, incl. -128)"""
    d = (rng.random((rows, K // 32)) * 2e-3 + 1e-5).astype(np.float16)
    d[0, 0] = np.float16(6.1e-5)                                            # fp16 subnormal-adjacent scale
    i = rng.integers(-128, 128, (rows, K // 32, 32)).astype(np.int8)
    raw = np.concatenate([d[..., None].view(np.uint8).reshape(rows, K // 32, 2), i.view(np.uint8)], axis=-1)
    return raw.reshape(rows, -1), d, i


@pytest.mark.parametrize("shape", [(64, 512, 192), (64, 256, 512), (32, 256, 512), (2, 3, 64)])
def test_q8mat_dequant_is_the_dense_binder_tensor(shape):
    rng = np.random.default_rng(sum(shape))
    rows, K = int(np.prod(shape[:-1])), shape[-1]
    raw, d, i = _q8_0_bytes(rows, K, rng)
    qm = Q8Mat.from_q8_0(raw, shape)
    ref = (d.astype(np.float32)[..., None] * i.astype(np.float32)).reshape(shape)
    got = np.array(qm.dequant())
    assert got.dtype == np.float32 and np.array_equal(got, ref)
    assert qm.dtype == mx.float32 and qm.shape == shape and qm.nbytes < ref.nbytes // 3


@pytest.mark.parametrize("shape,T", [((64, 512, 192), 1), ((64, 256, 512), 1), ((32, 256, 512), 4), ((64, 512, 192), 8)])
def test_absorb_q8mat_matches_fp32(shape, T):
    rng = np.random.default_rng(T)
    raw, d, i = _q8_0_bytes(int(np.prod(shape[:-1])), shape[-1], rng)
    qm = Q8Mat.from_q8_0(raw, shape)
    w = mx.array((d.astype(np.float32)[..., None] * i.astype(np.float32)).reshape(shape))
    x = mx.array(rng.standard_normal((1, shape[0], T, shape[-1])).astype(np.float32))
    for xx in (x, x.astype(mx.float16)):
        y, yq = _absorb(xx, w), _absorb(xx, qm)
        assert yq.shape == y.shape and yq.dtype == y.dtype == mx.float32
        rel = float(mx.max(mx.abs(yq - y)).item()) / float(mx.max(mx.abs(y)).item())
        assert rel < 1e-5, rel                                              # fp32 accumulation order only (weights identical)
    assert np.array_equal(np.array(qm.swapaxes(-1, -2)), np.array(w.swapaxes(-1, -2)))       # other readers: the exact dense tensor
    assert np.array_equal(np.array(qm.astype(mx.float16)), np.array(w.astype(mx.float16)))


def test_role_names():
    for n in ("layers.3.attn.k_b.weight", "layers.3.attn.v_b", "blk.3.attn_k_b.weight", "layers.0.attn_v_b.weight"):
        assert _mla_absorb_role(n), n
    for n in ("layers.3.attn.kv_b.weight", "layers.3.engram.kv_b.weight", "blk.3.attn_q_b.weight", "layers.3.ffn.gate_exps.weight", "k_bias"):
        assert not _mla_absorb_role(n), n
