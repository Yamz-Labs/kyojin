"""The block drafter's one-launch attention on MLX against the plain maths in fp32: rings not full, wrapped, with holes, windows, causal blocks,
more sessions than one launch binds."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import draft_attn as DA, metal_nax  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

pytestmark = pytest.mark.skipif(not (mx.metal.is_available() and metal_nax.nax_available()), reason="no tensor units")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)                 # the folder's fixture puts the tests on the CPU, where this kernel is refused


def rand(rng, *shape, dtype=mx.bfloat16):
    return mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dtype)


def ring_positions(R, anchor, held, holes):
    """slot = position % R, the last `held` positions below the anchor; `holes` slots emptied, a few positions past the anchor left in place"""
    p = np.full((R,), -1.0, np.float32)
    for x in range(max(0, anchor - held), anchor + 3):
        p[x % R] = x
    for h in holes:
        p[h % R] = -1.0
    return mx.array(p)


def plain(q, k, v, ck, cv, cp, anchor, window, ctx_window, causal):
    """q [B, NH, D], k / v [B, NKV, D], ck / cv [NKV, R, D], cp [R] -> [B, NH * D] in fp32"""
    B, NH, D = q.shape
    q, k, v, ck, cv = (np.asarray(a.astype(mx.float32)) for a in (q, k, v, ck, cv))
    cp = np.asarray(cp)
    NKV = ck.shape[0]
    G = NH // NKV
    out = np.zeros((B, NH, D), np.float32)
    for t in range(B):
        seen = (cp >= 0) & (cp < anchor)
        if ctx_window:
            seen &= cp >= anchor - ctx_window
        if window:
            seen &= cp > anchor + t - window
        own = np.arange(B) <= (t if causal else B)
        for h in range(NH):
            g = h // G
            keys = np.concatenate([ck[g][seen], k[own, g]])
            vals = np.concatenate([cv[g][seen], v[own, g]])
            s = keys @ q[t, h] * D ** -0.5
            w = np.exp(s - s.max())
            out[t, h] = (w / w.sum()) @ vals
    return out.reshape(B, NH * D)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("N,B,NH,NKV,D,R,window,ctx_window,causal", [
    (1, 16, 32, 8, 128, 2047, 0, 0, False), (3, 16, 8, 2, 128, 640, 0, 0, False), (2, 8, 4, 4, 64, 333, 0, 0, True),
    (2, 16, 16, 4, 128, 512, 64, 0, True), (2, 16, 8, 2, 128, 512, 0, 100, False), (11, 4, 4, 2, 128, 96, 0, 0, False)])
def test_sessions_equal_the_plain_maths(dtype, N, B, NH, NKV, D, R, window, ctx_window, causal):
    rng = np.random.default_rng(N * 100 + R)
    q, k, v = rand(rng, N, B, NH, D, dtype=dtype), rand(rng, N, B, NKV, D, dtype=dtype), rand(rng, N, B, NKV, D, dtype=dtype)
    anchors, rings = [], []
    for n in range(N):
        anchor = [5, R // 2, 3 * R + 7, 0][n % 4]                   # short, half full, wrapped, nothing read yet
        holes = range(anchor - 9, anchor - 2) if n % 4 == 2 else ()
        anchors.append(anchor)
        rings.append((rand(rng, NKV, R, D, dtype=dtype), rand(rng, NKV, R, D, dtype=dtype), ring_positions(R, anchor, R, holes)))
    assert DA.takes(q, rings)
    got = np.asarray(DA.attend(q, k, v, rings, mx.array(anchors), D ** -0.5, window, ctx_window, causal).astype(mx.float32))
    assert got.shape == (N * B, NH * D)
    for n, (ck, cv, cp) in enumerate(rings):
        want = plain(q[n], k[n], v[n], ck, cv, cp, anchors[n], window, ctx_window, causal)
        np.testing.assert_allclose(got[n * B:(n + 1) * B], want, atol=2e-2, rtol=2e-2)


def test_a_session_has_the_same_bits_alone_and_among_others():
    rng = np.random.default_rng(7)
    q, k, v = rand(rng, 3, 16, 8, 128), rand(rng, 3, 16, 2, 128), rand(rng, 3, 16, 2, 128)
    rings = [(rand(rng, 2, 1024, 128), rand(rng, 2, 1024, 128), ring_positions(1024, a, 1024, ())) for a in (40, 800, 4000)]
    anchors = mx.array([40, 800, 4000])
    together = DA.attend(q, k, v, rings, anchors, 128 ** -0.5)
    for n in range(3):
        alone = DA.attend(q[n:n + 1], k[n:n + 1], v[n:n + 1], rings[n:n + 1], anchors[n:n + 1], 128 ** -0.5)
        assert mx.array_equal(alone, together[n * 16:(n + 1) * 16]).item()


def test_the_table_serves_it():
    assert get_ops("mlx").draft_attends() and not get_ops("mlx").draft_launches()
