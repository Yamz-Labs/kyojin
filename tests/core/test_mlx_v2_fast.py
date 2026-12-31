# SPDX-License-Identifier: MIT
"""Unit tests for Milestone 5 MLX speed optimizations (Qwen3.5 fast SDPA+GDN+compile, ERNIE HCA query-blocking, fused mHC, per_e release)."""
from __future__ import annotations

import contextlib

import pytest

mx = pytest.importorskip("mlx.core")


@contextlib.contextmanager
def _without(obj, name):
    """reference arm: the fast feature `name` of `obj` is absent (the code takes its generic path)"""
    saved = getattr(obj, name)
    delattr(obj, name)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def test_qwen35_fixed_gqa_sdpa_matches_reference(monkeypatch):
    from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks
    from kyojin_core.backends.mlx_mla import FixedMlaKV, MlaKV

    class _B(GqaGdnBlocks):
        def _linear(self, x, w):
            return x @ w.T

    mx.random.seed(0)
    b = _B()
    T, nh, nkv, hd = 16, 8, 2, 64
    q = mx.random.normal((T, nh * hd)).astype(mx.float16)
    k = mx.random.normal((T, nkv * hd)).astype(mx.float16)
    v = mx.random.normal((T, nkv * hd)).astype(mx.float16)
    pos = mx.arange(T, dtype=mx.int32)

    st_ref = MlaKV()
    st_fix = FixedMlaKV(64)
    with _without(mx.fast, "scaled_dot_product_attention"):
        y_ref = b.attn_gqa(q, k, v, pos, n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st_ref)
    y_fix = b.attn_gqa(q, k, v, pos, n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st_fix)
    mx.eval(y_ref, y_fix)
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_fix.astype(mx.float32)))) < 5e-3

    # T=1 decode parity against growing reference
    q1 = mx.random.normal((1, nh * hd)).astype(mx.float16)
    k1 = mx.random.normal((1, nkv * hd)).astype(mx.float16)
    v1 = mx.random.normal((1, nkv * hd)).astype(mx.float16)
    p1 = mx.array([T], dtype=mx.int32)
    with _without(mx.fast, "scaled_dot_product_attention"):
        o1_ref = b.attn_gqa(q1, k1, v1, p1, n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st_ref)
    o1_fix = b.attn_gqa(q1, k1, v1, p1, n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st_fix)
    mx.eval(o1_ref, o1_fix)
    assert float(mx.max(mx.abs(o1_ref.astype(mx.float32) - o1_fix.astype(mx.float32)))) < 5e-3

    # Second eager chunk (off > 0) with window > 0
    q2 = mx.random.normal((12, nh * hd)).astype(mx.float16)
    k2 = mx.random.normal((12, nkv * hd)).astype(mx.float16)
    v2 = mx.random.normal((12, nkv * hd)).astype(mx.float16)
    p2 = mx.arange(T + 1, T + 13, dtype=mx.int32)
    with _without(mx.fast, "scaled_dot_product_attention"):
        o2_ref = b.attn_gqa(q2, k2, v2, p2, n_head=nh, n_kv=nkv, head_dim=hd, window=8, state=st_ref)
    o2_fix = b.attn_gqa(q2, k2, v2, p2, n_head=nh, n_kv=nkv, head_dim=hd, window=8, state=st_fix)
    mx.eval(o2_ref, o2_fix)
    assert float(mx.max(mx.abs(o2_ref.astype(mx.float32) - o2_fix.astype(mx.float32)))) < 5e-3

    # Capacity overflow raises cleanly instead of silently clamping
    # (a prompt chunk; the rows of a verify step stay on the device and the stepper refuses them before the pass)
    q3, k3, v3 = (mx.random.normal((40, n * hd)).astype(mx.float16) for n in (nh, nkv, nkv))
    with pytest.raises(ValueError, match="exceeds FixedMlaKV cap"):
        b.attn_gqa(q3, k3, v3, mx.arange(30, 70, dtype=mx.int32), n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st_fix)


def test_qwen35_gdn_fast_matches_reference_and_decode_step(monkeypatch):
    from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks, RecState
    from kyojin_core.backends.mlx_mla import FixedRecState

    class _B(GqaGdnBlocks):
        def _linear(self, x, w):
            return x @ w.T

    mx.random.seed(1)
    b = _B()
    T, D, hk, hv, dk, dv, ck = 12, 64, 2, 4, 32, 32, 4
    C = 2 * hk * dk + hv * dv
    x = mx.random.normal((T, D)).astype(mx.float16) * 0.2
    x1 = mx.random.normal((1, D)).astype(mx.float16) * 0.2
    qkv = mx.random.normal((C, D)).astype(mx.float16) * 0.1
    z = mx.random.normal((hv * dv, D)).astype(mx.float16) * 0.1
    a = mx.random.normal((hv, D)).astype(mx.float16) * 0.1
    bw = mx.random.normal((hv, D)).astype(mx.float16) * 0.1
    conv = mx.random.normal((C, 1, ck)).astype(mx.float16) * 0.2
    A_log = mx.zeros((hv,), dtype=mx.float32)
    dt_bias = mx.zeros((hv,), dtype=mx.float32)
    norm = mx.ones((dv,), dtype=mx.float32)
    o = mx.random.normal((D, hv * dv)).astype(mx.float16) * 0.1

    kw = dict(n_k=hk, n_v=hv, dk=dk, dv=dv, conv_k=ck, eps=1e-6, qkv=qkv, z=z, a=a, b=bw, conv=conv, A_log=A_log, dt_bias=dt_bias, norm=norm, o=o)
    st_ref = RecState()
    st_fix = FixedRecState()
    with _without(mx.fast, "gated_delta_update"):
        y_ref = b.gdn(x, state=st_ref, **kw)
        y1_ref = b.gdn(x1, state=st_ref, **kw)
    y_fast = b.gdn(x, state=st_fix, **kw)
    y1_fast = b.gdn(x1, state=st_fix, **kw)
    mx.eval(y_ref, y1_ref, y_fast, y1_fast, st_fix)
    assert float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_fast.astype(mx.float32)))) < 5e-3
    assert float(mx.max(mx.abs(y1_ref.astype(mx.float32) - y1_fast.astype(mx.float32)))) < 5e-3
    assert "hist" in st_fix and "S" in st_fix


def test_fixed_rec_state_kind_does_not_noop_rewind():
    from kyojin_core.engine import state_kinds  # noqa: F401
    from kyojin_core.backends.mlx_mla import FixedMlaKV, FixedRecState
    from kyojin_core.spec.state_iface import _kind_of, rewind_states, snapshot_states, restore_states

    kv = FixedMlaKV(32)
    rec = FixedRecState()
    rec["hist"] = mx.ones((3, 8), dtype=mx.float16)
    rec["S"] = mx.ones((1, 2, 4, 4), dtype=mx.float32)

    assert _kind_of(kv).name == "mlx_mla_fixed"
    assert _kind_of(rec).name == "mlx_recurrent"

    states = {"kv0": kv, "rec0": rec}
    snap = snapshot_states(states)
    rec["hist"] = mx.zeros((3, 8), dtype=mx.float16)
    assert rewind_states(states, snap, keep=1) is False
    restore_states(states, snap)
    assert float(mx.sum(rec["hist"]).item()) == 24.0


def test_ernie_hc_gates_native_only_uses_fused_split(monkeypatch):
    from kyojin_core import identity
    from kyojin_core.backends.mlx import MLXBackend

    identity.clear_external()
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    mx.random.seed(3)
    hc, H = 4, 256
    M = (2 + hc) * hc
    fn = mx.random.normal((M, hc * H)).astype(mx.float32) * 0.02
    base = mx.random.normal((M,)).astype(mx.float32) * 0.1
    scale = mx.array([0.1, 0.1, 0.1], dtype=mx.float32)
    x = mx.random.normal((8, hc, H)).astype(mx.bfloat16)
    be = MLXBackend()
    pre, post, comb = be.hc_gates(x, hc=hc, eps=1e-6, hc_eps=1e-4, magnitude=2.0, iters=20, fn=fn, base=base, scale=scale, eps_mode="outside_sqrt")
    mx.eval(pre, post, comb)
    assert pre.shape == (8, hc) and comb.shape == (8, hc, hc)
    assert identity.external_deps() == []
