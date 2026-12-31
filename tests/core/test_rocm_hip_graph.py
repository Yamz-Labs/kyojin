"""Unit tests for M20B TorchRocmBackend HIP-graph capture readiness, ConvRing state, and MLX ablate/situ fixes."""
from __future__ import annotations

import types
import pytest

torch = pytest.importorskip("torch")


def test_conv_ring_in_place_reset_rewind_and_prefix_snapshot():
    from kyojin_core.spec.state_iface import reset_states, rewind_states, restore_states, snapshot_prefix, restore_prefix, snapshot_states, _kind_of

    ring = torch.ones(16, 32, dtype=torch.float32)
    orig_ptr = ring.data_ptr()
    states = {"conv0": {"ring": ring, "p": {0: 5, 16: 5}, "spec": {"channels": 32}}}

    # Does NOT match attn_swa_pool dicts (which have "ring" + "np" and no "p")
    assert _kind_of({"ring": ring, "n": 4, "np": 2}) is None or _kind_of({"ring": ring, "n": 4, "np": 2}).name != "conv_ring"

    # Prefix snapshot + restore in-place (preserves tensor address for captured graphs)
    snap = snapshot_prefix(states)
    assert snap is not None
    ring.fill_(9.0)
    states["conv0"]["p"] = {0: 12, 16: 12}
    assert restore_prefix(states, snap) is True
    assert states["conv0"]["ring"].data_ptr() == orig_ptr
    assert torch.allclose(states["conv0"]["ring"], torch.ones(16, 32))
    assert states["conv0"]["p"] == {0: 5, 16: 5}

    # Truncation probe without "p" returns False (forces restore_prefix(psnap) instead of silent ring corruption)
    assert rewind_states(states, {"conv0": {"n": 0}}, keep=3) is False

    # Rewind advances p from snap by keep; rewind_rows rejects rows > 13 or rows - keep > 13
    s0 = snapshot_states(states)
    states["conv0"]["p"] = {0: 9, 16: 9}
    assert rewind_states(states, s0, keep=2, rows=4) is True
    assert states["conv0"]["p"] == {0: 7, 16: 7}
    assert rewind_states(states, s0, keep=1, rows=16) is False
    assert rewind_states(states, s0, keep=10, rows=14) is False

    # Importing CudaBackend must NOT shadow state_iface.StaticKV or break snapshot_prefix
    import kyojin_core.backends.cuda.backend  # noqa: F401
    kv_st = {"kv0": {"kk": torch.zeros(2, 16, 4), "vv": torch.zeros(2, 16, 4), "n": 5}}
    assert _kind_of(kv_st["kv0"]).name == "static_kv"
    kv_snap = snapshot_prefix(kv_st)
    assert kv_snap is not None and kv_snap["kv0"] == ("n", 5)

    # restore_states preserves ring and spec in place
    restore_states(states, s0)
    assert states["conv0"]["ring"].data_ptr() == orig_ptr
    assert states["conv0"]["spec"] == {"channels": 32}
    assert states["conv0"]["p"] == {0: 5, 16: 5}

    # Reset zeroes ring IN PLACE (keeps buffer address)
    reset_states(states)
    assert states["conv0"]["ring"].data_ptr() == orig_ptr
    assert torch.count_nonzero(states["conv0"]["ring"]) == 0
    assert states["conv0"]["p"] == {}


def test_torch_rocm_plan_graph_gates_capture_safe(monkeypatch):
    from kyojin_core.backends.torch_rocm import TorchRocmBackend

    be = TorchRocmBackend("cpu")
    n_attn = types.SimpleNamespace(block="attn_gqa_bias_sink", state="kv0", params={"head_dim": 128}, weights={})
    n_conv = types.SimpleNamespace(block="short_conv", state="conv0", params={"k": 4, "channels": 2304}, weights={})
    n_gdn = types.SimpleNamespace(block="gdn", state="rec0", params={}, weights={})
    g_ink2 = types.SimpleNamespace(required_blocks=lambda: {"embed", "short_conv", "attn_gqa_bias_sink", "moe_experts", "lm_head"}, nodes=[n_attn, n_conv])
    g_gdn = types.SimpleNamespace(required_blocks=lambda: {"embed", "gdn", "lm_head"}, nodes=[n_gdn])
    g_ds41 = types.SimpleNamespace(required_blocks=lambda: {"embed", "engram_qk", "attn_mla_dsa", "moe_experts", "lm_head"}, nodes=[])
    n_hy4_eng = types.SimpleNamespace(block="engram", state="eng0", params={}, weights={})
    n_hy4_kp = types.SimpleNamespace(block="kpool_indexer", state="kp0", params={"kpool": 8, "head_dim": 128, "rope_dim": 64}, weights={"value": "v"})
    n_hy4_win = types.SimpleNamespace(block="attn_mla", state="kv0", params={"n_head": 16, "kv_lora": 512, "rope_dim": 64, "window": 256, "masked": False}, weights={})
    n_hy4_bad = types.SimpleNamespace(block="attn_mla", state="kv1", params={"n_head": 16, "kv_lora": 512, "rope_dim": 64, "window": 256, "masked": True}, weights={})
    g_hy4_ok = types.SimpleNamespace(required_blocks=lambda: {"embed", "engram", "kpool_indexer", "attn_mla", "lm_head"}, nodes=[n_hy4_eng, n_hy4_kp, n_hy4_win])
    g_hy4_bad = types.SimpleNamespace(required_blocks=lambda: {"embed", "engram", "attn_mla", "lm_head"}, nodes=[n_hy4_eng, n_hy4_bad])

    be.plan_graph(g_ink2)
    assert be._graph_ok is True
    assert be.capture_safe() is False  # CPU device never claims CUDA/HIP graph safe
    be.dev = types.SimpleNamespace(type="cuda")
    assert be.capture_safe() is True

    be.plan_graph(g_hy4_ok)
    assert be._graph_ok is True
    assert be.capture_safe() is True
    assert be.capture_safe_multi() is True                                      # T-row capture-safe paths for the k-pool indexer / windowed MLA

    for bad_g in (g_gdn, g_ds41, g_hy4_bad):
        be.plan_graph(bad_g)
        assert be._graph_ok is False
        assert be.capture_safe() is False

    # Capture-safe attn_swa_pool (D=128..512, pow2 ratio<=256) + unmasked full attn_mla (window=0)
    n_swa = types.SimpleNamespace(block="attn_swa_pool", state="sp0", params={"n_head": 64, "head_dim": 512, "rope_dim": 64, "window": 128, "ratio": 128}, weights={})
    n_mla_full = types.SimpleNamespace(block="attn_mla", state="mla0", params={"n_head": 64, "kv_lora": 512, "rope_dim": 64, "window": 0, "masked": False}, weights={})
    n_swa_bad = types.SimpleNamespace(block="attn_swa_pool", state="sp1", params={"n_head": 64, "head_dim": 512, "rope_dim": 64, "window": 128, "ratio": 96}, weights={})
    g_swa_mla = types.SimpleNamespace(required_blocks=lambda: {"embed", "attn_swa_pool", "attn_mla", "lm_head"}, nodes=[n_swa, n_mla_full])
    g_swa_bad = types.SimpleNamespace(required_blocks=lambda: {"embed", "attn_swa_pool", "lm_head"}, nodes=[n_swa_bad])

    be.plan_graph(g_swa_mla)
    assert be._graph_ok is True and be.capture_safe() is True and be.capture_safe_multi() is True
    be.plan_graph(g_swa_bad)
    assert be.capture_safe() is False


def test_swa_ring_pool_kind_in_place_arm_rewind_and_restore():
    import kyojin_core.backends.attn_kernels  # noqa: F401  (registers graph.swa_ring.RingPoolKind)
    from kyojin_core.spec.state_iface import arm_states, reset_states, restore_states, rewind_states, snapshot_states, _kind_of

    W, R, D = 16, 16, 8
    ring = torch.arange(32 * D, dtype=torch.float32).reshape(32, D)
    kvc = torch.arange(R * D, dtype=torch.float32).reshape(R, D)
    sc = -kvc.clone()
    pool = torch.zeros(4, D, dtype=torch.float32)
    r_ptr, k_ptr, s_ptr = ring.data_ptr(), kvc.data_ptr(), sc.data_ptr()
    st = {"ring_buf": ring, "n": 14, "pool": pool, "np": 0, "_W": W, "_ratio": R, "kvc_buf": kvc, "sc_buf": sc}
    states = {"sp0": st}

    assert _kind_of(st).name == "swa_ring_pool"
    assert arm_states(states, 4) == 1
    assert st["_rrec"].shape == (4, D) and st["_krec"].shape == (4, D) and st["_srec"].shape == (4, D)

    # Simulate 4 verify writes at pos 14..17 saving old slots into _rrec/_krec/_srec
    snap_l = snapshot_states(states, light=True)
    snap_f = snapshot_states(states, light=False)
    for j in range(4):
        p = 14 + j
        st["_rrec"][j].copy_(ring[p % 32])
        st["_krec"][j].copy_(kvc[p % R])
        st["_srec"][j].copy_(sc[p % R])
        ring[p % 32].fill_(100.0 + j)
        kvc[p % R].fill_(200.0 + j)
        sc[p % R].fill_(300.0 + j)
    st["n"] = 18
    st["np"] = 18 // R

    # Rewind keeping first 2 rows (pos 14, 15 kept -> np=1; pos 16, 17 restored)
    assert rewind_states(states, snap_l, keep=2, rows=4) is True
    assert st["n"] == 16 and st["np"] == 1
    assert ring.data_ptr() == r_ptr and kvc.data_ptr() == k_ptr and sc.data_ptr() == s_ptr
    assert torch.all(ring[14] == 100.0) and torch.all(ring[15] == 101.0)
    assert torch.allclose(ring[16], snap_f["sp0"]["ring_buf"][16])
    assert torch.allclose(ring[17], snap_f["sp0"]["ring_buf"][17])
    assert torch.allclose(kvc[0], snap_f["sp0"]["kvc_buf"][0])
    assert torch.allclose(sc[1], snap_f["sp0"]["sc_buf"][1])

    # Restore full snapshot & reset preserve tensor pointers in place
    restore_states(states, snap_f)
    assert st["n"] == 14 and st["np"] == 0 and torch.allclose(ring, snap_f["sp0"]["ring_buf"])
    assert ring.data_ptr() == r_ptr and kvc.data_ptr() == k_ptr
    reset_states(states)
    assert st["n"] == 0 and st["np"] == 0 and torch.count_nonzero(ring) == 0 and ring.data_ptr() == r_ptr


def test_cuda_backend_plan_graph_gates_capture_safe(monkeypatch):
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_kernels import CUDA as B

    be = CudaBackend("cpu")
    n_attn = types.SimpleNamespace(block="attn_gqa_bias_sink", state="kv0", params={"head_dim": 128}, weights={})
    n_conv = types.SimpleNamespace(block="short_conv", state="conv0", params={"k": 4, "channels": 2304}, weights={})
    n_moe_ok = types.SimpleNamespace(block="moe_experts", state="", params={"act": "situ", "beta": 4.0}, weights={})
    n_moe_bad = types.SimpleNamespace(block="moe_experts", state="", params={"act": "swiglu", "beta": 0.0}, weights={})
    n_gdn = types.SimpleNamespace(block="gdn", state="rec0", params={}, weights={})
    n_conv0 = types.SimpleNamespace(block="short_conv", state="conv0", params={"k": 4, "channels": 0}, weights={})
    n_attn64 = types.SimpleNamespace(block="attn_gqa_bias_sink", state="kv0", params={"head_dim": 64}, weights={})
    g_ink2 = types.SimpleNamespace(required_blocks=lambda: {"embed", "short_conv", "attn_gqa_bias_sink", "moe_experts", "lm_head"}, nodes=[n_attn, n_conv, n_moe_ok])
    g_gdn = types.SimpleNamespace(required_blocks=lambda: {"embed", "gdn", "lm_head"}, nodes=[n_gdn])
    g_engram = types.SimpleNamespace(required_blocks=lambda: {"embed", "engram_qk", "lm_head"}, nodes=[])
    g_bad_moe = types.SimpleNamespace(required_blocks=lambda: {"embed", "moe_experts", "lm_head"}, nodes=[n_moe_bad])
    g_bad_conv = types.SimpleNamespace(required_blocks=lambda: {"embed", "short_conv", "lm_head"}, nodes=[n_conv0])
    g_bad_attn = types.SimpleNamespace(required_blocks=lambda: {"embed", "attn_gqa_bias_sink", "lm_head"}, nodes=[n_attn64])

    monkeypatch.setattr(B, "available", lambda: True)
    be.plan_graph(g_ink2)
    assert be._graph_ok is True
    assert be.capture_safe() is False  # CPU device never claims CUDA graph safe
    be.dev = types.SimpleNamespace(type="cuda")
    assert be.capture_safe() is True
    monkeypatch.setattr(B, "available", lambda: False)
    assert be.capture_safe() is False
    monkeypatch.setattr(B, "available", lambda: True)
    for bad_g in (g_gdn, g_engram, g_bad_moe, g_bad_conv, g_bad_attn):
        be.plan_graph(bad_g)
        assert be._graph_ok is False
        assert be.capture_safe() is False


def test_executor_sets_and_restores_cur_pos():
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Graph, Node

    seen = []

    class DummyBe:
        name = "dummy"
        _cur_pos = "sentinel"

        def embed(self, tokens, *, norm_eps, table, norm=None, scale=1.0):
            seen.append(self._cur_pos)
            return tokens.float().unsqueeze(-1)

    g = Graph("t", {}, ("tokens", "pos"), ("h",), [Node("e", "embed", ("tokens",), ("h",), {"norm_eps": 0.0}, {"table": "t"})], {})
    be = DummyBe()
    ex = Executor(g, be, lambda _n: torch.zeros(4, 1))
    pos = torch.tensor([7])
    ex.run(tokens=torch.tensor([1]), pos=pos)
    assert len(seen) == 1 and seen[0] is pos
    assert be._cur_pos == "sentinel"


def test_head_last_row_slices_torch_ref_lm_head():
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.backends import exl3_kernels as EK
    from kyojin_core.graph.logits_op import head_rows
    from kyojin_core.spec.state_iface import head_last_row

    be = TorchRef("cpu")
    x2 = torch.randn(16, 8)
    w = torch.randn(12, 8)
    full2 = be.lm_head(x2, vocab=10, softcap=0.0, weight=w)
    assert full2.shape == (16, 10)
    with head_last_row():
        last2 = be.lm_head(x2, vocab=10, softcap=0.0, weight=w)
    assert last2.shape == (1, 10)
    assert torch.allclose(last2, full2[-1:], atol=1e-6)

    # 3D [B, T, D] slices axis -2 (sequence), never axis 0 (batch)
    x3 = torch.randn(3, 5, 8)
    with head_last_row():
        last3 = be.lm_head(x3, vocab=10, softcap=0.0, weight=w)
    assert last3.shape == (3, 1, 10)
    assert torch.allclose(last3, be.lm_head(x3[:, -1:, :], vocab=10, softcap=0.0, weight=w), atol=1e-6)

    # Exl3Mixin lm_head helper also slices axis -2 (never drops batch items on 3D or T==1)
    seen = []
    orig_lin = EK.linear
    try:
        EK.linear = lambda _o, h, _w: (seen.append(tuple(h.shape)), torch.zeros(*h.shape[:-1], 12))[1]
        with head_last_row():
            EK.lm_head(None, head_rows(None, torch.zeros(3, 5, 8)), 10, 0.0, None)
            EK.lm_head(None, head_rows(None, torch.zeros(3, 1, 8)), 10, 0.0, None)
    finally:
        EK.linear = orig_lin
    assert seen == [(3, 1, 8), (3, 1, 8)]
