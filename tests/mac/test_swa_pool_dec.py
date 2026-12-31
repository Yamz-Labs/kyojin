import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import swa_pool_dec as SD  # noqa: E402
from tests.mlx.attn_oracles import swa_pool  # noqa: E402

pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal GPU only")


def case(T, H, hd, W, P, ratio, ctx, sink=True, seed=0):
    k = mx.random.split(mx.random.key(seed), 6)
    keys = mx.random.normal((W + T, hd), key=k[0])
    kpos = mx.concatenate([mx.arange(ctx - W, ctx, dtype=mx.int32), mx.arange(ctx, ctx + T, dtype=mx.int32)])
    kpos = mx.where(kpos < 0, -1, kpos)
    pos = mx.arange(ctx, ctx + T, dtype=mx.int32)
    q = mx.random.normal((T, H, hd), key=k[1])
    pool = mx.random.normal((P, hd), key=k[2]) if P else None
    sinks = mx.random.normal((H,), key=k[3]) if sink else None
    return q, keys, kpos, pos, pool, sinks


@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("ctx,P", [(5, 129), (200, 129), (8192, 129), (40000, 321)])
@pytest.mark.parametrize("sink", [True, False])
def test_matches_reference(T, ctx, P, sink):
    q, keys, kpos, pos, pool, sinks = case(T, 16, 512, 128, P, 128, ctx, sink)
    got = SD.attend(q, keys, kpos, pos, pool, sinks, window=128, ratio=128, scale=512 ** -0.5)
    ref = swa_pool(q, keys, kpos, pos, pool, sinks, window=128, ratio=128, scale=512 ** -0.5)
    assert float(mx.abs(got - ref).max()) < 2e-4


def test_hd768_and_compile():
    q, keys, kpos, pos, pool, sinks = case(2, 8, 768, 128, 129, 128, 3000)
    f = lambda a, b, c, d, e, g: SD.attend(a, b, c, d, e, g, window=128, ratio=128, scale=768 ** -0.5)
    ref = swa_pool(q, keys, kpos, pos, pool, sinks, window=128, ratio=128, scale=768 ** -0.5)
    for fn in (f, mx.compile(f)):
        got = fn(q, keys, kpos, pos, pool, sinks)
        assert float(mx.abs(got - ref).max()) < 2e-4


@pytest.mark.parametrize("N", [1, 4, 12])
def test_lanes_bit_equal_to_per_lane(N):
    cs = [case(1, 4, 128, 32, 0, 4, 40 + 37 * i, seed=i) for i in range(N)]
    pools = [mx.random.normal((3 + 5 * i, 128), key=mx.random.key(100 + i)) for i in range(N)]
    kw = dict(window=32, ratio=4, scale=128 ** -0.5)
    sinks = cs[0][5]
    got = SD.attend_lanes(mx.stack([c[0] for c in cs]), mx.stack([c[1] for c in cs]), mx.stack([c[2] for c in cs]), mx.stack([c[3] for c in cs]), pools, sinks, **kw)
    want = mx.stack([SD.attend(c[0], c[1], c[2], c[3], p, sinks, **kw) for c, p in zip(cs, pools)])
    ref = mx.stack([swa_pool(c[0], c[1], c[2], c[3], p, sinks, **kw) for c, p in zip(cs, pools)])
    assert bool(mx.array_equal(got, want))
    assert float(mx.abs(got - ref).max()) < 2e-4
