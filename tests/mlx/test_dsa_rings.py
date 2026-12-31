"""The ring of a multi-row DSA pass: the ring its last row reads is the layer's, and a rewind takes the ring of the last row it keeps == the slots written one by one."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")

W, D = 128, 512


def bits(a):
    return np.array(a.view(mx.uint16))


@pytest.mark.parametrize("p0", [3, 126, 1000])
@pytest.mark.parametrize("M", [2, 4, 8])
def test_last_ring_and_every_rewind(p0, M):
    from kyojin_core.backends.mlx_mla_dsa_cache import MlaDsaCache
    from kyojin_core.ext.mlx import fuse_attn as fa
    mx.random.seed(p0 + M)
    ring, rows = mx.random.normal((1, W, D)).astype(mx.float16), mx.random.normal((M, D)).astype(mx.float16)
    want = [bits(ring).copy()]
    for j in range(M):
        want.append(want[-1].copy())
        want[-1][0, (p0 + j) % W] = bits(rows)[j]
    for keep in range(1, M + 1):
        c = MlaDsaCache(1, [0], W)
        c.window[0] = ring
        c.record_light_verify(p0, M, 1)
        c.put_rings(0, fa.kv_apply(ring, rows, mx.arange(p0, p0 + M, dtype=mx.int32)))
        assert np.array_equal(bits(c.window[0]), want[M])
        kept = c.window[0]
        c._rewind_light_impl(p0, keep)
        assert np.array_equal(bits(c.window[0]), want[keep]) and np.array_equal(bits(kept), want[M])
        snap = c.clone()
        assert np.array_equal(bits(snap.window[0]), want[keep])
        c.put_rings(0, fa.kv_apply(c.window[0], rows[:1], mx.array([p0 + keep], dtype=mx.int32)))      # one row: nothing kept beside it
        assert c._rows_of(0) is None and np.array_equal(bits(snap.window[0]), want[keep])
    c = MlaDsaCache(1, [0], W)                                   # a pass that keeps no row: the slots from before it
    c.window[0] = ring
    c.record_light_verify(p0, M, 1)
    c.put_rings(0, fa.kv_apply(ring, rows, mx.arange(p0, p0 + M, dtype=mx.int32)))
    c._rewind_light_impl(p0, 0)
    assert np.array_equal(bits(c.window[0]), want[0])
