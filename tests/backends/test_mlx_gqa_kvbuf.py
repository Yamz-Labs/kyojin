import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.fixture(autouse=True)
def _cpu():
    mx.set_default_device(mx.cpu)


H, KV, HD = 4, 2, 16


def _run(monkeypatch, buf: bool, calls, dtype=np.float32):
    """attn_gqa on a growing MlaKV over a call sequence [(T, rewind_keep or None)]: outputs per call + the final n"""
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import MlaKV, rewind_mla
    if not buf:
        monkeypatch.delattr(MlaKV, "gqa_write")                       # reference arm: no in-place rows hook, the per-call concat path (undone at test end)
    be, st = MLXBackend(), MlaKV()
    rng = np.random.default_rng(3)
    outs = []
    for T, keep in calls:
        n0 = st.n
        q = mx.array(rng.normal(size=(T, H * HD)).astype(dtype))
        k = mx.array(rng.normal(size=(T, KV * HD)).astype(dtype))
        v = mx.array(rng.normal(size=(T, KV * HD)).astype(dtype))
        pos = mx.arange(n0, n0 + T, dtype=mx.int32)
        o = be.attn_gqa(q, k, v, pos, n_head=H, n_kv=KV, head_dim=HD, window=0, state=st)
        mx.eval(o)
        outs.append(np.array(o))
        if keep is not None:
            assert rewind_mla(st, n0, keep) is True
            assert st.n == n0 + keep
    return outs, st


CALLS = [(37, None), (1, None), (3, 1), (1, None), (3, 3), (200, None), (1, None), (2, 0), (40, None), (1, None)]   # crosses the 256-row step


def test_rows_buffer_equals_concat_path(monkeypatch):
    """K / V rows written in place in a growing buffer == the old per-call concat, prefill / decode / spec rewinds"""
    a, sa = _run(monkeypatch, True, CALLS)
    b, sb = _run(monkeypatch, False, CALLS)
    assert sa.gk is not None and sb.gk is None and sa.n == sb.n
    assert int(sa.gk.shape[2]) % 256 == 0 and int(sa.gk.shape[2]) >= sa.n
    for i, (x, y) in enumerate(zip(a, b)):
        assert np.abs(x - y).max() <= 1e-5, (i, np.abs(x - y).max())


def test_state_kind_rewind_and_snapshot_use_the_live_rows(monkeypatch):
    """the generic spec path (state_iface snapshot / rewind on the GrowMla kind) cuts the live row count of the buffer"""
    from kyojin_core.engine import state_kinds  # noqa: F401  (registers the MLX kinds, as the engine)
    from kyojin_core.spec.state_iface import rewind_states, snapshot_states
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import MlaKV
    be, st = MLXBackend(), MlaKV()
    rng = np.random.default_rng(0)

    def call(T):
        n0 = st.n
        q, k, v = (mx.array(rng.normal(size=(T, s)).astype(np.float32)) for s in (H * HD, KV * HD, KV * HD))
        return be.attn_gqa(q, k, v, mx.arange(n0, n0 + T, dtype=mx.int32), n_head=H, n_kv=KV, head_dim=HD, window=0, state=st)
    mx.eval(call(10))
    states = {"L0": st}
    snap = snapshot_states(states)
    mx.eval(call(3))
    assert st.n == 13
    assert rewind_states(states, snap, 1) is not False
    assert st.n == 11


def test_deepcopy_does_not_alias_the_buffer(monkeypatch):
    """a forked state (session fork / snapshot copy) keeps its rows when the original writes on"""
    import copy
    a, st = _run(monkeypatch, True, [(5, None)])
    c = copy.deepcopy(st)
    before = np.array(c.gk[..., :5, :])
    from kyojin_core.backends.mlx import MLXBackend
    q = mx.ones((4, H * HD)); k = mx.ones((4, KV * HD)) * 7; v = mx.ones((4, KV * HD)) * 7
    mx.eval(MLXBackend().attn_gqa(q, k, v, mx.arange(5, 9, dtype=mx.int32), n_head=H, n_kv=KV, head_dim=HD, window=0, state=st))
    st2 = copy.deepcopy(c)
    mx.eval(MLXBackend().attn_gqa(q[:1], k[:1] * 0, v[:1] * 0, mx.arange(5, 6, dtype=mx.int32), n_head=H, n_kv=KV, head_dim=HD, window=0, state=st2))
    assert c.n == 5 and np.array_equal(np.array(c.gk[..., :5, :]), before)
    assert float(np.array(st.gk[..., 5, :]).min()) == 7.0
