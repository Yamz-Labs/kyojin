"""The verify rows of many sessions in one attention launch (msattn.sdpa_rows_sessions) == masked fp32 attention, row by row; a session has the same bits alone and
among others."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import msattn as MS  # noqa: E402
from kyojin_core.ext.mlx import sdpa_dec as SD  # noqa: E402

pytestmark = pytest.mark.skipif(not (mx.metal.is_available() and SD.nax_ok()), reason="matrix units")


@pytest.fixture(autouse=True)
def _gpu(_restore_kernel_switches):
    mx.set_default_device(mx.gpu)                 # the folder's fixture puts the tests on the CPU, where this kernel is refused


def _case(B, H, K, T, D, cap, seed, dtype):
    rng = np.random.default_rng(seed)
    make = lambda *s: mx.array(rng.normal(size=s).astype(np.float32) * 0.6).astype(dtype)
    return make(B, H, T, D), [make(1, K, cap, D) for _ in range(B)], [make(1, K, cap, D) for _ in range(B)]


def _reference(q, k, v, n, window, scale):
    """[T, H * D] in fp32: row t is the row of key n - T + t"""
    H, T, D = q.shape[1:]
    at, keys = mx.arange(n - T, n)[:, None], mx.arange(k.shape[2])[None]
    see = keys <= at
    if window:
        see = see & (keys > at - window)
    y = mx.fast.scaled_dot_product_attention(*(x.astype(mx.float32) for x in (q, k, v)), scale=scale, mask=see)
    return np.array(y[0].transpose(1, 0, 2).reshape(T, H * D))


@pytest.mark.parametrize("H,K,D", [(32, 2, 128), (16, 4, 128), (16, 2, 256)])
@pytest.mark.parametrize("window", [0, 1025, 2048])
@pytest.mark.parametrize("T", [2, 4, 8, 9, 13, 16, 27, 32])                 # past SD.MAX_T the rows are cut into chunks
def test_rows_of_all_sessions_in_one_launch(H, K, D, window, T):
    B, cap = 5, 6144
    if not SD.takes(H, K, min(T, SD.MAX_T), min(cap, window + T - 1) if window else cap, D):
        pytest.skip("shape left to the stock kernels")
    q, ks, vs = _case(B, H, K, T, D, cap, H + T + window, mx.float16)
    lens, scale = [cap, 4100, 2049, 1030, T], D ** -0.5
    y = MS.sdpa_rows_sessions(q, ks, vs, scale, mx.array(lens, dtype=mx.int32), window, cap)
    assert y.shape == (B * T, H * D) and y.dtype == mx.float16
    for b, n in enumerate(lens):
        got, want = np.array(y[b * T:(b + 1) * T].astype(mx.float32)), _reference(q[b:b + 1], ks[b], vs[b], n, window, scale)
        assert np.abs(got - want).max() < 2e-3, (b, n)
        alone = MS.sdpa_rows_sessions(q[b:b + 1], ks[b:b + 1], vs[b:b + 1], scale, mx.array([n], dtype=mx.int32), window, cap)
        assert mx.array_equal(alone, y[b * T:(b + 1) * T]).item()


def test_more_sessions_than_one_launch_binds():
    B, T, cap = MS.MS_SLOTS + 2, 2, 8192
    q, ks, vs = _case(B, 16, 4, T, 128, cap, 3, mx.bfloat16)
    lens = mx.array([cap - 7 * b for b in range(B)], dtype=mx.int32)
    y = MS.sdpa_rows_sessions(q, ks, vs, 0.1, lens, 0, cap)
    assert y is not None and y.shape == (B * T, 16 * 128)
    for b in range(B):
        assert mx.array_equal(y[b * T:(b + 1) * T], MS.sdpa_rows_sessions(q[b:b + 1], ks[b:b + 1], vs[b:b + 1], 0.1, lens[b:b + 1], 0, cap)).item()


@pytest.mark.parametrize("window", [0, 2048])
def test_a_chunk_of_a_deep_verify_has_the_bits_of_a_shallow_one(window):
    """13 rows run as two chunks of 7 (rows 0..6 and 6..12): each equals the 7-row call that ends where it ends"""
    B, H, K, D, T, cap = 3, 32, 2, 128, 13, 6144
    q, ks, vs = _case(B, H, K, T, D, cap, 11, mx.float16)
    lens = mx.array([cap, 4100, 2049], dtype=mx.int32)
    y = MS.sdpa_rows_sessions(q, ks, vs, 0.1, lens, window, cap).reshape(B, T, -1)
    head = MS.sdpa_rows_sessions(q[:, :, :7], ks, vs, 0.1, lens - 6, window, cap).reshape(B, 7, -1)
    tail = MS.sdpa_rows_sessions(q[:, :, 6:], ks, vs, 0.1, lens, window, cap).reshape(B, 7, -1)
    assert mx.array_equal(y[:, :7], head).item() and mx.array_equal(y[:, 7:], tail[:, 1:]).item()
