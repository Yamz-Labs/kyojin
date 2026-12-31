"""graph/swa_block: the compressor chunk step and the query blocks, on every OpTable"""
import numpy as np
import pytest

from kyojin_core.graph import swa_block as SB
from kyojin_core.graph.ops import get_ops


def _ops(fw):
    pytest.importorskip("mlx.core" if fw == "mlx" else "torch")
    return get_ops(fw)


@pytest.mark.parametrize("fw", ["mlx", "torch"])
@pytest.mark.parametrize("chunks", [[13], [1] * 13, [3, 9, 1], [8, 4, 1]])
def test_compress_chunk_is_chunk_invariant(fw, chunks):
    o = _ops(fw)
    rows = np.arange(13, dtype=np.float32)[:, None].repeat(2, 1)
    opened = [o.asarray(rows[:0]), o.asarray(rows[:0])]
    seen, a = [], 0
    for c in chunks:
        x = o.asarray(rows[a:a + c])
        ent, opened = SB.compress_chunk(o, opened, (x, x), o.asarray(np.arange(a, a + c, dtype=np.int32)), 4,
                                                lambda k, s, starts: (o.to_numpy(k)[:, :, 0], o.to_numpy(starts)))
        if ent is not None:
            seen += [(list(k), int(p)) for k, p in zip(*ent)]
        a += c
    assert seen == [([0, 1, 2, 3], 0), ([4, 5, 6, 7], 4), ([8, 9, 10, 11], 8)]
    assert [o.to_numpy(r)[:, 0].tolist() for r in opened] == [[12], [12]]


@pytest.mark.parametrize("fw", ["mlx", "torch"])
def test_query_blocks_match_the_dense_window(fw):
    o = _ops(fw)
    W, T, qb, window = 3, 7, 4, 3
    pos = np.arange(10, 10 + T, dtype=np.int32)
    kpos = np.concatenate([np.array([-1, 8, 9], np.int32), pos])
    idx, pp, vis = (o.to_numpy(a) for a in SB.query_blocks(o, o.asarray(kpos), o.asarray(pos), window=window, qb=qb))
    for i, p in enumerate(pos):
        b, r = divmod(i, qb)
        assert pp[b, r] == p
        want = [j for j, k in enumerate(kpos) if 0 <= k <= p and p - k < window]
        assert sorted(idx[b][vis[b, r].astype(bool)].tolist()) == want
    assert idx.shape == (2, W + qb) and idx.max() < W + T


@pytest.mark.parametrize("fw", ["mlx", "torch"])
@pytest.mark.parametrize("warm", [0, 3, 40])
def test_long_chunk_matches_row_by_row(fw, warm):
    """a prompt chunk longer than the window (block form) equals the same rows fed one at a time, whatever the ring already holds"""
    o = _ops(fw)
    if fw == "mlx":
        from kyojin_core.backends.mlx_swa_pool import MlxSwaPool as BE
    else:
        from kyojin_core.backends.torch_ref import TorchSwaPoolAttn as BE
    H, HD, W, T = 2, 16, 8, 30
    r = np.random.default_rng(0)
    f = lambda *s: o.asarray((r.standard_normal(s) * 0.5).astype(np.float32))
    q, kv, x = f(warm + T, H * HD), f(warm + T, HD), f(warm + T, 24)
    kw = dict(n_head=H, head_dim=HD, rope_dim=8, window=W, ratio=4, eps=1e-6, base=1e4, sinks=f(H), ckv=f(HD, 24), cgate=f(HD, 24),
              cape=f(4, HD), cnorm=o.asarray(np.ones(HD, np.float32)))

    def run(sizes):
        be, st, out, a = BE(), {}, [], 0
        for n in sizes:
            pos = o.asarray(np.arange(a, a + n, dtype=np.int32 if fw == "mlx" else np.int64))
            out.append(o.to_numpy(be.attn_swa_pool(q[a:a + n], kv[a:a + n], x[a:a + n], pos, state=st, **kw)))
            a += n
        return np.concatenate(out)

    head = [warm] if warm else []
    np.testing.assert_allclose(run(head + [T]), run(head + [1] * T), atol=2e-3)
