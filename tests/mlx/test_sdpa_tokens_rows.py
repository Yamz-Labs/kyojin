"""token-gathered GQA prefill kernel (ext/mlx/sdpa_len.sdpa_tokens_rows) == mx.fast.scaled_dot_product_attention over the gathered keys + bool mask, bit for bit (K >= 1024)"""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import sdpa_len as SL


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("Hq,D", [(16, 256), (8, 128)])
def test_matches_gathered_sdpa(dt, Hq, D):
    mx.set_default_device(mx.gpu)
    mx.random.seed(3)
    T, S, K = 40, 3000, 1024
    k = mx.random.normal((S, D)).astype(dt); v = mx.random.normal((S, D)).astype(dt)
    q = mx.random.normal((1, Hq, T, D)).astype(dt)
    idx = mx.sort(mx.random.randint(0, S, (T, K)).astype(mx.int32), axis=-1)
    ok = mx.random.uniform(shape=(T, K)) > 0.1
    assert SL.routes_tokens(q, k[None, None], v[None, None], idx) or S < SL.MIN_KEYS
    got = SL.sdpa_tokens_rows(q, k[None, None], v[None, None], D ** -0.5, idx, ok)[0].transpose(1, 0, 2)
    ref = mx.fast.scaled_dot_product_attention(q[0].transpose(1, 0, 2)[:, :, None, :], k[idx][:, None], v[idx][:, None], scale=D ** -0.5,
                                               mask=ok[:, None, None, :])[:, :, 0, :]
    mx.eval(got, ref)
    assert bool(mx.array_equal(got, ref).item())          # bit-identical to the stock 2-pass vector kernel
