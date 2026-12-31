# SPDX-License-Identifier: MIT
"""Unit tests for Milestone 21B-3:
- Shared-memo Stepper.snapshot/restore for cross-layer shared states (DS4.1 MlaDsaCache)
- Thread-local page-aligned F_NOCACHE _FdPool.pread_into
- FixedBiasSinkKV / FixedConvState & _all_states_fixed for compiled Inkling 2 MLX
- qwen4_exp graph builder + hc_gated_mix + qsa_indexer + gguf_common integer tensor loading
- ModelOpt NVFP4/MXFP8 reference dequant & dense_or_raw validation
"""
from __future__ import annotations

import copy
import os
import tempfile
import threading

import numpy as np
import pytest


def test_stepper_snapshot_restore_preserves_shared_cache():
    """Multiple state slots sharing one object (e.g. 40 DS4.1 layers sharing one MlaDsaCache)
    must remain bound to ONE shared clone after snapshot() and restore(), isolated from the snapshot."""
    from kyojin_core.backends.mlx_stepper import Stepper

    class SharedCache:
        def __init__(self, n):
            self.offset = 0
            self.slots = [None] * n

        def clone(self):
            c = SharedCache(len(self.slots))
            c.offset = self.offset
            c.slots = list(self.slots)
            return c

    class LayerState:
        def __init__(self, layer, cache):
            self.layer = layer
            self.n = 0
            self.cache = cache

        def __deepcopy__(self, memo):
            st = LayerState.__new__(LayerState)
            memo[id(self)] = st
            st.layer = self.layer
            st.n = self.n
            cid = id(self.cache)
            if cid not in memo:
                memo[cid] = self.cache.clone()
            st.cache = memo[cid]
            return st

    class DummyExec:
        def __init__(self):
            shared = SharedCache(4)
            self.state = {f"kv{i}": LayerState(i, shared) for i in range(4)}

    ex = DummyExec()
    st = Stepper(ex, compile=False)
    empty = st.snapshot()

    # Mutate live state
    ex.state["kv0"].cache.offset = 17
    ex.state["kv0"].cache.slots[0] = "hello"
    ex.state["kv0"].n = 17
    mid = st.snapshot()

    # Restore empty -> all 4 layers must still share ONE cache, with offset == 0
    st.restore(empty)
    caches_empty = {id(ex.state[f"kv{i}"].cache) for i in range(4)}
    assert len(caches_empty) == 1
    assert ex.state["kv0"].cache.offset == 0
    assert ex.state["kv3"].cache.slots[0] is None

    # Mutate live after empty restore -> must NOT pollute empty or mid snapshots
    ex.state["kv1"].cache.offset = 99
    assert ex.state["kv2"].cache.offset == 99  # shared!

    # Restore mid -> all 4 layers must share ONE cache with offset == 17, isolated from live mutation
    st.restore(mid)
    caches_mid = {id(ex.state[f"kv{i}"].cache) for i in range(4)}
    assert len(caches_mid) == 1
    assert ex.state["kv2"].cache.offset == 17
    assert ex.state["kv3"].cache.slots[0] == "hello"

    # Re-restore empty -> still clean offset == 0
    st.restore(empty)
    assert ex.state["kv0"].cache.offset == 0


def test_fdpool_aligned_pread_multithreaded():
    """_FdPool.pread_into handles unaligned offsets/lengths across 16KB page boundaries safely under concurrent threads."""
    from kyojin_core.weights.pack_bind import _FdPool

    rng = np.random.default_rng(42)
    payload = rng.integers(0, 256, size=100_000, dtype=np.uint8).tobytes()
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(payload)
        path = tf.name
    pool = _FdPool()
    errors = []
    try:
        spans = [
            (0, 17),
            (13, 4096),
            (16380, 32775),
            (32768, 16384),
            (49151, 50000),
            (99990, 10),
        ]

        def worker(tid):
            try:
                for off, length in spans:
                    got = bytes(pool.pread(path, off, length))
                    assert got == payload[off:off + length], f"tid={tid} mismatch at {off}:{length}"
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errors, f"Concurrent pread errors: {errors}"
    finally:
        pool.close()
        os.unlink(path)


def test_qwen4_exp_builder_and_blocks():
    """build_qwen4_exp constructs a valid Graph with hc_gated_mix, gdn, qsa_indexer, ple_ngram, and moe_experts;
    TorchRef blocks run cleanly on CPU."""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.builders.hf_hybrid import build_qwen4_exp

    cfg = {
        "model_type": "qwen4_exp_text",
        "num_hidden_layers": 4,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "hc_num_streams": 2,
        "hc_use_gated_mix": True,
        "full_attention_interval": 4,
        "qsa_num_heads": 2,
        "qsa_head_dim": 8,
        "qsa_budget": 8,
        "qsa_compress_ratio": 4,
        "ple_layer_ids": [2],
        "ple_ngram_size": 3,
        "ple_heads_per_ngram": 2,
        "ple_conv_kernel_size": 2,
        "eos_token_id": 0,
    }
    g = build_qwen4_exp(cfg)
    blocks = g.required_blocks()
    assert {"hc_gated_mix", "gdn", "qsa_indexer", "ple_ngram", "attn_gqa", "moe_route", "moe_experts"} <= blocks

    be = TorchRef("cpu")
    # hc_gated_mix
    T, hc, D = 3, 2, 32
    x = torch.randn(T, hc, D)
    norm_w = torch.zeros(hc * D)
    down_w = torch.randn(16, hc * D) * 0.1
    up_w = torch.randn(hc * D, 16) * 0.1
    inj_w = torch.randn(hc, hc * D) * 0.1
    mixed, inj = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm_w, down=down_w, up=up_w, inject=inj_w)
    assert mixed.shape == (T, D) and inj.shape == (T, hc)
    mixed_only = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=False, norm=norm_w, down=down_w, up=up_w)
    assert mixed_only.shape == (T, D)

    # qsa_indexer: <= budget returns None, > budget returns bool allow mask [T, n_tot]
    st = {}
    qk_w = torch.randn((2 + 1) * 8, D) * 0.1
    qn_w = torch.zeros(8)
    kn_w = torch.zeros(8)
    allow0 = be.qsa_indexer(
        torch.randn(8, D), torch.arange(8), n_head=2, head_dim=8, budget=8, compress_ratio=4,
        rope_dim=4, rope_base=10000.0, eps=1e-6, qk=qk_w, q_norm=qn_w, k_norm=kn_w, state=st,
    )
    assert allow0 is None
    allow1 = be.qsa_indexer(
        torch.randn(8, D), torch.arange(8, 16), n_head=2, head_dim=8, budget=8, compress_ratio=4,
        rope_dim=4, rope_base=10000.0, eps=1e-6, qk=qk_w, q_norm=qn_w, k_norm=kn_w, state=st,
    )
    allow1 = allow1.to_dense_mask(16)
    assert allow1.dtype == torch.bool and allow1.shape == (8, 16)
    # Every query must at least attend to itself
    for t in range(8):
        assert bool(allow1[t, 8 + t].item())


def test_gguf_common_dense_or_raw_loads_int_tensors():
    """dense_or_raw converts small i64/i32 tensors (e.g. PLE multipliers/offsets) into torch.Tensor."""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_weights_backend import dense_or_raw

    class FakeTensor:
        def __init__(self, arr, fmt):
            self._arr = arr
            self.fmt = fmt
            self.shape = arr.shape
            self.nbytes = arr.nbytes
            self.loc = ("fake", 0)

        def view(self):
            return memoryview(self._arr).cast("B")

    class FakeWS:
        def __init__(self):
            self._d = {
                "mult": FakeTensor(np.array([11, 23, 37], dtype=np.int64), "i64"),
                "offs": FakeTensor(np.array([0, 100], dtype=np.int32), "i32"),
            }

        def __contains__(self, k):
            return k in self._d

        def get(self, k):
            return self._d[k]

    W = dense_or_raw(FakeWS(), "cpu")
    m = W("mult")
    o = W("offs")
    assert torch.is_tensor(m) and m.dtype == torch.int64 and m.tolist() == [11, 23, 37]
    assert torch.is_tensor(o) and o.dtype == torch.int32 and o.tolist() == [0, 100]


def test_mlx_all_states_fixed_and_table_alias():
    """Verify _all_states_fixed accepts conv/kv/swa_pool/recurrent (excluding dsv4) and the tables declare inkling2_loop / deepseek_v41 / qwen3_moe."""
    from kyojin_core.server.mlx_meta import _all_states_fixed
    from kyojin_core.weights.names import family_for

    assert family_for("inkling2_loop") == "inkling2"
    assert family_for("deepseek_v41") == "ds41"
    assert family_for("qwen3_moe") == "qwen3moe"

    class G:
        def __init__(self, states):
            self.states = states

    assert _all_states_fixed(G({"c0": {"kind": "conv"}, "kv0": {"kind": "kv", "bias_sink": True}}))
    assert _all_states_fixed(G({"kv0": {"kind": "kv", "mla_dsa": {}}}))                   # lends its arrays to compiled steps
    assert not _all_states_fixed(G({"ng0": {"kind": "ngram"}}))


@pytest.mark.usefixtures("mlx_cpu")
def test_mlx_fixed_bias_sink_and_conv_state():
    """Verify FixedBiasSinkKV and FixedConvState from new_state_fixed work on MLX."""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import FixedBiasSinkKV, FixedConvState, new_state_fixed

    mk = new_state_fixed(32)
    kv = mk("kv0", {"kind": "kv", "bias_sink": True})
    cv = mk("conv0", {"kind": "conv", "channels": 8})
    assert isinstance(kv, FixedBiasSinkKV) and kv.fixed and kv.cap == 32
    assert isinstance(cv, FixedConvState) and cv.spec["channels"] == 8

    be = MLXBackend()
    x = mx.ones((2, 8), dtype=mx.float32)
    taps = mx.zeros((8, 4), dtype=mx.float32)
    y = be.short_conv(x, k=4, channels=8, dynamic=False, off=0, heads=2, taps=taps, state=cv)
    hist = cv["hist"] if "hist" in cv else cv["h0"]                  # the Metal conv kernel (hybrid_ops_metal, GPU default) keeps the tail under h<off> (+ x<off> on a fixed state), the generic path under "hist"
    mx.eval(y, hist)
    assert y.shape == (2, 8) and hist.shape == (3, 8)

    # Multi-row SWA prefill past window must match growing dict state (no live-key overwrite)
    rng = np.random.default_rng(7)
    W, nh, nkv, hd, ext = 4, 2, 1, 8, 4
    kv_fix = mk("kv_swa", {"kind": "kv", "bias_sink": True})
    kv_grow = {}
    for p0, T in ((0, 4), (4, 3), (7, 1)):
        q = mx.array(rng.standard_normal((T, nh * hd)).astype(np.float32))
        k = mx.array(rng.standard_normal((T, nkv * hd)).astype(np.float32))
        v = mx.array(rng.standard_normal((T, nkv * hd)).astype(np.float32))
        tab = mx.array(rng.standard_normal((T, nh, ext)).astype(np.float32)) * 0.1
        sinks = mx.zeros((T, nh), dtype=mx.float32)
        pos = mx.arange(p0, p0 + T, dtype=mx.int32)
        o_fix = be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, n_head=nh, n_kv=nkv, head_dim=hd, glob=False, window=W, ext=ext, state=kv_fix)
        o_grow = be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, n_head=nh, n_kv=nkv, head_dim=hd, glob=False, window=W, ext=ext, state=kv_grow)
        mx.eval(o_fix, o_grow)
        np.testing.assert_allclose(np.array(o_fix), np.array(o_grow), atol=1e-4, rtol=1e-4)

    # Sigmoid+bias router must compute sigmoid, NOT sqrtsoftplus (regression guard for fuse_router dispatch)
    rx = mx.array([[1.0, -1.0, 0.5, -0.5]], dtype=mx.float32)
    rw = mx.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=mx.float32)
    rb = mx.zeros((4,), dtype=mx.float32)
    sel_sig, w_sig = be.moe_route(rx, top_k=2, score="sigmoid", norm=False, scale=1.0, router=rw, bias=rb)
    mx.eval(sel_sig, w_sig)
    expected_top = 1.0 / (1.0 + np.exp(-1.0))
    np.testing.assert_allclose(float(w_sig[0, 0].item()), expected_top, atol=1e-5)


def test_qsa_indexer_self_attention_at_block_boundary():
    """qsa_indexer must always allow self-attention and current block even when (pos + 1) % r == 0."""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef

    be = TorchRef("cpu")
    st = {}
    D, nh, hd, r, budget = 16, 2, 8, 4, 8
    qk_w = torch.randn((nh + 1) * hd, D) * 0.1
    qn_w, kn_w = torch.zeros(hd), torch.zeros(hd)
    # Prefill 16 tokens (> budget 8), including pos=11 and pos=15 where (pos+1)%4 == 0
    allow = be.qsa_indexer(
        torch.randn(16, D), torch.arange(16), n_head=nh, head_dim=hd, budget=budget, compress_ratio=r,
        rope_dim=4, rope_base=10000.0, eps=1e-6, qk=qk_w, q_norm=qn_w, k_norm=kn_w, state=st,
    )
    allow = allow.to_dense_mask(16)
    assert allow.shape == (16, 16)
    for p in range(16):
        assert bool(allow[p, p].item()), f"token {p} masked from self"
        # Current block start to p must all be visible
        b0 = (p // r) * r
        assert bool(allow[p, b0:p + 1].all().item()), f"token {p} missing current block [{b0}:{p + 1}]"
    # Single-token decode step at pos=16,17,18,19 (pos=19 has (pos+1)%4 == 0)
    for p in range(16, 20):
        a1 = be.qsa_indexer(
            torch.randn(1, D), torch.tensor([p]), n_head=nh, head_dim=hd, budget=budget, compress_ratio=r,
            rope_dim=4, rope_base=10000.0, eps=1e-6, qk=qk_w, q_norm=qn_w, k_norm=kn_w, state=st,
        )
        a1 = a1.to_dense_mask(p + 1)
        assert a1.shape == (1, p + 1)
        assert bool(a1[0, p].item()), f"decode token {p} masked from self"



def test_qsa_indexer_without_triton_uses_the_einsum(monkeypatch):
    """a box without triton (CPU / Mac torch): TorchRef.qsa_indexer falls back to the einsum scorer instead of raising ImportError"""
    import sys
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef

    monkeypatch.setitem(sys.modules, "triton", None)                    # `import triton` raises ImportError
    monkeypatch.delitem(sys.modules, "kyojin_core.backends.triton_qsa_score", raising=False)
    torch.manual_seed(0)
    D, nh, hd, r, budget = 16, 2, 8, 4, 8
    qk_w = torch.randn((nh + 1) * hd, D) * 0.1
    zero = torch.zeros(hd)
    allow = TorchRef("cpu").qsa_indexer(torch.randn(24, D), torch.arange(24), n_head=nh, head_dim=hd, budget=budget, compress_ratio=r,
                                        rope_dim=4, rope_base=10000.0, eps=1e-6, qk=qk_w, q_norm=zero, k_norm=zero, state={})
    allow = allow.to_dense_mask(24)
    assert allow.shape == (24, 24)
