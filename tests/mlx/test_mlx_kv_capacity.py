"""Fixed-KV buffers follow the live rows (cap_bucket), not the configured context (--ctx): two configured capacities at the same live length
hold the same buffer shapes and give bit-identical attention output; growth keeps the rows written so far."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def test_fixed_kv_buffers_follow_live_rows_not_configured_cap():
    mx.set_default_device(mx.cpu)
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import FixedMlaKV, cap_bucket
    H, KV, D = 2, 1, 8
    rng = np.random.default_rng(0)
    q = mx.array(rng.standard_normal((300, H * D)).astype(np.float32))
    k0 = mx.array(rng.standard_normal((300, KV * D)).astype(np.float32))
    v0 = mx.array(rng.standard_normal((300, KV * D)).astype(np.float32))
    q1 = mx.array(rng.standard_normal((1, H * D)).astype(np.float32))
    k1 = mx.array(rng.standard_normal((1, KV * D)).astype(np.float32))
    v1 = mx.array(rng.standard_normal((1, KV * D)).astype(np.float32))
    outs, shapes = [], []
    for cap in (2048, 8192):
        be, st = MLXBackend(), FixedMlaKV(cap, {"kind": "kv"})
        st.grow_cap(cap_bucket(300))
        be.attn_gqa(q, k0, v0, mx.arange(300), n_head=H, n_kv=KV, head_dim=D, window=0, state=st)
        st.live = st.cap
        o = be.attn_gqa(q1, k1, v1, mx.array([300]), n_head=H, n_kv=KV, head_dim=D, window=0, state=st)
        outs.append(np.array(o))
        shapes.append((tuple(st["k"].shape), st.cap))
    assert shapes[0] == shapes[1] and shapes[0][1] == cap_bucket(300) < 2048 and shapes[0][0][2] == cap_bucket(300)
    assert np.array_equal(outs[0], outs[1])


def test_fixed_kv_growth_keeps_written_rows_and_pads_zeros():
    from kyojin_core.backends.mlx_mla import FixedMlaKV
    st = FixedMlaKV(8192, {"kind": "kv"})
    rows = np.arange(1024 * 4, dtype=np.float32).reshape(1024, 4)
    st["kv"] = mx.array(rows)
    assert st.cap == 1024
    st.grow_cap(2048)
    assert st["kv"].shape == (2048, 4) and st.cap == 2048
    assert np.array_equal(np.array(st["kv"][:1024]), rows)
    assert float(mx.abs(st["kv"][1024:]).max().item()) == 0.0
    st.grow_cap(100000)                                     # capped at the configured capacity
    assert st.cap == 8192 and st["kv"].shape == (8192, 4)
    assert np.array_equal(np.array(st["kv"][:1024]), rows)


def test_stepper_set_live_grows_fixed_kv_capacity_to_live_bucket():
    from types import SimpleNamespace
    from kyojin_core.backends.mlx_mla import FixedMlaKV, cap_bucket
    from kyojin_core.backends.mlx_stepper import Stepper
    st = Stepper.__new__(Stepper)
    a, b = FixedMlaKV(2048, {"kind": "kv"}), FixedMlaKV(8192, {"kind": "kv"})
    st.ex = SimpleNamespace(state={"kv2048": a, "kv8192": b})
    st._set_live(300)
    assert a.cap == b.cap == cap_bucket(300) == 1024 and a.live == b.live == 1024
    st._set_live(1500)
    assert a.cap == b.cap == cap_bucket(1500) == 1536 and a.live == b.live == cap_bucket(1500)
    st._set_live(100, mincap=2048)                              # a lane-set floor grows both to the same capacity
    assert a.cap == b.cap == 2048 and a.live == b.live == 2048
    st._set_live(9000)                                          # capped at each state's configured maxcap
    assert a.cap == a.maxcap == 2048 and b.cap == b.maxcap == 8192
