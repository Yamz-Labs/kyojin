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
    assert be.rope_heads_sessions(x, mx.zeros((3, 2), dtype=mx.int32), sessions=2, rows=1, dims=64, base=1e4, head_dim=128) is None


def test_flat_rows_prepares_mrope_grid_positions():
    """Unequal-draft verify (FlatRows) with nonzero mRoPE deltas prepares grid rope_pos to 1-D before rope_heads_sessions."""
    from types import SimpleNamespace
    from kyojin_core.graph.batch import run_batch
    from kyojin_core.graph.flat_rows import FlatRows, lane_positions, layout
    from kyojin_core.graph.spec import Graph, Node

    be = SparseMlaBlocks()
    H, hd, dims, base = 2, 64, 64, 1e4
    g = Graph(
        model_type="toy_mrope",
        config={"rope_parameters": {"mrope_section": [12, 10, 10], "mrope_interleaved": True}},
        inputs=("tokens", "pos", "rope_pos"),
        outputs=("q_rot",),
        nodes=[
            Node("rot", "rope_heads", ("tokens", "pos"), ("q_rot",), dict(dims=dims, base=base, head_dim=hd, mode="neox")),
        ],
    )
    ks, M, starts, deltas = [4, 1, 3], 5, [10, 20, 30], [0, -5, 7]
    S = sum(k + 1 for k in ks)
    gi, fi, offs = layout(ks, M, S)
    gp = lane_positions(starts, M)
    fl = FlatRows(M, mx.array(gi, dtype=mx.int32), mx.array(fi, dtype=mx.int32), mx.array(gp, dtype=mx.int32))
    x = mx.array(np.random.default_rng(7).standard_normal((S, H * hd)).astype(np.float32)).astype(mx.bfloat16)
    pos_flat = mx.array([gp[i] for i in fi], dtype=mx.int32)
    execs = [SimpleNamespace(g=g, be=be, w={}, state={}, rope_delta=d) for d in deltas]
    got = run_batch(execs, rows=M, flat=fl, tokens=x, pos=pos_flat)["q_rot"]
    assert got.shape == x.shape
    ref = mx.concatenate([
        be.rope_heads(x[offs[i]:offs[i + 1]], pos_flat[offs[i]:offs[i + 1]] + deltas[i], dims=dims, base=base, head_dim=hd, mode="neox")
        for i in range(len(ks))
    ])
    assert mx.array_equal(got, ref).item()
