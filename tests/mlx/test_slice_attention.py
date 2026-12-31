"""prompt rows over the keys each one selected on the matrix unit (ext/mlx/sparse_attn.slice_attention) == the fp64 softmax over the same keys, with the
rounding of the fused sdpa."""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import sparse_attn as SA  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available() or not SA._nax(), reason="needs the matrix unit")


def _case(T, N, K, H, kv, D, dt=mx.float16):
    mx.random.seed(3)
    q, k, v = (mx.random.normal(s).astype(dt) for s in ((T, H, D), (N, kv, D), (N, kv, D)))
    r = mx.where(mx.arange(N)[None] > mx.arange(N - T, N)[:, None], -1.0, mx.random.uniform(shape=(T, N)))
    idx = mx.argsort(-r, axis=1)[:, :K]
    return q, k, v, idx, mx.take_along_axis(r, idx, 1) >= 0


def _want(q, k, v, idx, ok):
    T, H, D = q.shape
    with mx.stream(mx.cpu):
        q, k, v = (x.astype(mx.float64) for x in (q, k, v))
        s = mx.einsum("tkgd,tnkd->tkgn", q.reshape(T, k.shape[1], -1, D), k[idx]) * D ** -0.5
        p = mx.softmax(mx.where(ok[:, None, None], s, -mx.inf), -1)
        return mx.einsum("tkgn,tnkd->tkgd", p, v[idx]).reshape(T, H, D)


@pytest.mark.parametrize("T,N,K,H,kv,D", [(33, 300, 100, 16, 1, 256), (40, 40, 33, 32, 1, 128), (32, 700, 300, 32, 2, 256), (35, 1500, 1024, 64, 2, 128)])
def test_slice_is_the_softmax_over_the_selected_keys(T, N, K, H, kv, D):
    q, k, v, idx, ok = _case(T, N, K, H, kv, D)
    assert SA.slice_takes(q, k, v, K)
    want = _want(q, k, v, idx, ok)
    got = SA.slice_attention(q, k, v, idx, ok, D ** -0.5)
    with mx.stream(mx.cpu):
        assert mx.abs(got.astype(mx.float64) - want).max().item() < 1.1e-3


@pytest.mark.parametrize("T,N,K,H,kv,D", [(33, 300, 100, 16, 1, 256), (35, 1500, 1024, 64, 2, 128)])
def test_a_bf16_store_is_no_worse_than_the_fused_sdpa(T, N, K, H, kv, D):
    """the rounding of the [T, H, D] bf16 rows and nothing more: mean error at most the one of the fused sdpa over gathered keys"""
    q, k, v, idx, ok = _case(T, N, K, H, kv, D, mx.bfloat16)
    assert SA.slice_takes(q, k, v, K)
    want, sc = _want(q, k, v, idx, ok), D ** -0.5
    got, ref = SA.slice_attention(q, k, v, idx, ok, sc), get_ops("mlx").key_attend(q, k, v, idx, ok, sc, None)
    assert got.dtype == mx.bfloat16
    with mx.stream(mx.cpu):
        e, r = (mx.abs(x.astype(mx.float64) - want) for x in (got, ref))
        assert e.max().item() < 2 ** -7 * 1.05 and e.mean().item() <= r.mean().item() * 1.02


def test_store_views_and_the_op_table():
    """keys and values as strided views of a [kv, cap, D] store, through the call the models make"""
    q, k, v, idx, ok = _case(36, 1500, 1024, 32, 2, 128)
    ks, vs = (mx.concatenate([x.transpose(1, 0, 2), mx.full((2, 64, 128), mx.nan, mx.float16)], 1) for x in (k, v))
    assert SA.slice_takes(q, k, v, 1024) and not SA.slice_takes(q[:SA.SLICE_MIN - 1], k, v, 1024)
    a = SA.slice_attention(q, k, v, idx, ok, 128 ** -0.5)
    b = get_ops("mlx").key_rows(q, ks[:, :1500].transpose(1, 0, 2), vs[:, :1500].transpose(1, 0, 2), idx, ok, 128 ** -0.5, None, None, None, 0)
    assert mx.array_equal(a, b).item()
