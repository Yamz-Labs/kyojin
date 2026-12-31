"""rope_heads_sessions (batched decode: all sessions' rows in one rope, per-session offsets) == one rope_heads call per session, bitwise."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_sparse_mla import SparseMlaBlocks  # noqa: E402


@pytest.mark.parametrize("mode,dims,hd", [("neox", 64, 256), ("neox", 128, 128), ("norm", 64, 64), ("proportional", 64, 256)])
@pytest.mark.parametrize("rows", [1, 3])
def test_sessions_equal_per_session(mode, dims, hd, rows):
    be = SparseMlaBlocks()
    N, H = 5, 4
    starts = [0, 7, 130, 4095, 65000]
    x = mx.array(np.random.default_rng(1).standard_normal((N * rows, H * hd)).astype(np.float32)).astype(mx.bfloat16)
    pos = mx.array([p + i for p in starts for i in range(rows)], dtype=mx.int32)
    kw = dict(dims=dims, base=1e6, head_dim=hd, mode=mode)
    got = be.rope_heads_sessions(x, pos, sessions=N, rows=rows, **kw)
    ref = mx.concatenate([be.rope_heads(x[r * rows:(r + 1) * rows], pos[r * rows:(r + 1) * rows], **kw) for r in range(N)])
    assert got.shape == x.shape and got.dtype == x.dtype
    assert mx.array_equal(got, ref).item()


def test_declines_rope_pos_rows():
    be = SparseMlaBlocks()
    x = mx.zeros((2, 128))
    assert be.rope_heads_sessions(x, mx.array([0, 5]), rope_pos=mx.zeros((3, 2), dtype=mx.int32), sessions=2, rows=1, dims=64, base=1e4, head_dim=128) is None
