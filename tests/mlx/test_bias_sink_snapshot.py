"""FixedBiasSinkKV under speculative verify (engine/state_kinds.FixedBiasSink): a position-indexed layer (global, or no window) snapshots NO
array (a live reference blocks MLX's in-place update, so each verify step copied the capacity-sized buffers: Inkling2 at a 1M context, 33 GiB
per lane per step) and rewinds / restores in place; a window ring keeps its rows. Gate: after drafts are written and rejected, the next row's
attention output equals the run that never saw the drafts, for both layouts."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

H, KV, D, EXT, CAP = 4, 2, 16, 3, 48


def _rows(seed, T):
    rng = np.random.default_rng(seed)
    r = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))
    return r(T, H * D), r(T, KV * D), r(T, KV * D), r(T, H, EXT), r(T, H)


def _call(be, st, rows, pos, glob, window):
    q, k, v, tab, sinks = rows
    return be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, n_head=H, n_kv=KV, head_dim=D, glob=glob, window=window, ext=EXT, state=st)


def _cut(rows, a, b):
    return tuple(x[a:b] for x in rows)


def _run(glob, window, drafts):
    """prefix 10 rows; then rows at pos 10.. : with drafts, 4 rows written at 10..13 and only the first kept (rewind keep=1); then one row at 11"""
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import FixedBiasSinkKV
    from kyojin_core.engine.state_kinds import FixedBiasSink
    mx.set_default_device(mx.cpu)
    be, kind = MLXBackend(), FixedBiasSink()
    st = FixedBiasSinkKV(CAP, {"kind": "kv", "bias_sink": True, "glob": glob, "window": window})
    _call(be, st, _rows(1, 10), mx.arange(10), glob, window)
    step = _rows(2, 4)                                                 # row 0 = the accepted token, rows 1..3 = rejected drafts
    if drafts:
        snap = kind.snapshot(st)
        _call(be, st, step, mx.arange(10, 14), glob, window)
        assert kind.rewind(st, snap, 1)
    else:
        _call(be, st, _cut(step, 0, 1), mx.array([10]), glob, window)
    return np.array(_call(be, st, _rows(3, 1), mx.array([11]), glob, window)), st, kind


@pytest.mark.parametrize("glob,window", [(True, 0), (False, 0), (False, 6)])
def test_rejected_drafts_rewind_exactly(glob, window):
    ref, _, _ = _run(glob, window, drafts=False)
    got, _, _ = _run(glob, window, drafts=True)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6)


def test_position_indexed_snapshot_holds_no_buffer():
    _, st, kind = _run(True, 0, drafts=False)
    assert kind.snapshot(st) == {} and kind.snapshot_light(st) == {}     # no reference to k / v / kpos: in-place updates stay possible
    k = st["k"]
    kind.restore(st, {})                                               # restore after a failed rewind elsewhere: the buffers stay
    assert st["k"] is k and "v" in st and "kpos" in st
    _, ring, kind = _run(False, 6, drafts=False)
    snap = kind.snapshot(ring)
    assert snap["k"] is ring["k"] and ring["k"].shape[0] == 6            # the ring keeps its (window-sized) rows for rewind


def test_snapshot_states_through_the_registry():
    from kyojin_core.spec.state_iface import snapshot_states
    _, st, _ = _run(True, 0, drafts=False)
    _, ring, _ = _run(False, 6, drafts=False)
    snaps = snapshot_states({"g": st, "w": ring})
    assert snaps["g"] == {} and snaps["w"]["k"] is ring["k"]
