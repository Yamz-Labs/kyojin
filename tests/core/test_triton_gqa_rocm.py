"""Parity, state-rewind, and dispatch tests for device-neutral split-K Triton GQA (`triton_gqa` + `AttnKernels.attn_gqa`)."""
from __future__ import annotations

import pytest


def test_attn_dispatch_covers_rocm_gqa():
    from kyojin_core.attn_dispatch import COVERAGE

    rocm_entry = COVERAGE[("attn_gqa", "rocm")]
    assert "N/A" not in rocm_entry and "triton_gqa" in rocm_entry


def test_static_kv_state_kind_rewind_and_reset_ignores_packed():
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    from kyojin_core.spec.state_iface import _kind_of, reset_states, rewind_states, snapshot_states

    st = {"kk": "buf_k", "vv": "buf_v", "n": 5}
    k = _kind_of(st)
    assert k is not None and k.name in ("static_kv", "cuda_static_kv")

    snaps = snapshot_states({"kv0": st})
    st["n"] = 12
    assert rewind_states({"kv0": st}, snaps, keep=3)
    assert st["n"] == 8

    reset_states({"kv0": st})
    assert st["n"] == 0

    # Must not match packed quantized KV states (owned by PackedKV) or GLM-5 kpool indexer states ({n, gt, kk})
    import kyojin_core.kv.qc_static  # noqa: F401
    import kyojin_core.backends.cuda.backend  # noqa: F401
    import kyojin_core.backends.cuda.blocks_exl3_gdn_kda  # noqa: F401

    packed = {"kk": "q_k", "vv": "q_v", "n": 4, "_kvfmt": (4, 4)}
    kp = _kind_of(packed)
    assert kp is not None and kp.name == "packed_kv"
    kpool = {"n": 4, "gt": "gates", "kk": "keys_only"}
    kk = _kind_of(kpool)
    assert kk is None or kk.name not in ("static_kv", "cuda_static_kv")


def test_qwen35_tied_embeddings_fallback_to_embed_weight():
    from kyojin_core.graph.builders.hf_hybrid import build_qwen3_5

    cfg = {
        "model_type": "qwen3_5",
        "num_hidden_layers": 1,
        "rms_norm_eps": 1e-6,
        "head_dim": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "full_attention_interval": 1,
        "vocab_size": 128,
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
    }
    g_tied = build_qwen3_5(cfg, tensors={"embed.weight", "final_norm.weight"})
    head_tied = [n for n in g_tied.nodes if n.id == "head"][0]
    assert head_tied.weights["weight"] == "embed.weight"

    g_sep = build_qwen3_5(cfg, tensors={"embed.weight", "head.weight", "final_norm.weight"})
    head_sep = [n for n in g_sep.nodes if n.id == "head"][0]
    assert head_sep.weights["weight"] == "head.weight"


def test_backend_row_does_not_pick_cuda_only_row_on_hip(monkeypatch):
    from kyojin_core.server import graph_engine

    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)
    row = graph_engine.backend_row("qwen3_5", "cuda")
    assert row is None or row[1] == "hip"                             # the hip row (33c58161: every Strix Qwen), never the cuda-only row

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    row = graph_engine.backend_row("qwen3_5", "cuda")
    assert row is not None and row[2] == "cuda-glm-qwen"


def test_rocm_attn_gqa_parity_vs_torch_ref(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("GPU required for Triton GQA parity test")
    pytest.importorskip("triton")

    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.backends.torch_rocm import TorchRocmBackend

    dev = "cuda"
    be_fast = TorchRocmBackend(dev)
    be_ref = TorchRef(dev)
    torch.manual_seed(42)

    for n_head, n_kv, hd in ((16, 4, 128), (24, 4, 256)):
        st_fast, st_ref = {}, {}
        pos0 = 0
        # 1. Prefill T=64 (exercises SDPA enable_gqa path), then chunk T=32 (n0 > 0), then verify T=8 (split-K), then decode T=1 x 4 (attn_decode_static)
        for T in (64, 32, 8, 1, 1, 1, 1):
            q = torch.randn(T, n_head * hd, device=dev, dtype=torch.float32) * 0.25
            k = torch.randn(T, n_kv * hd, device=dev, dtype=torch.float32) * 0.25
            v = torch.randn(T, n_kv * hd, device=dev, dtype=torch.float32) * 0.25
            pos = torch.arange(pos0, pos0 + T, device=dev, dtype=torch.long)
            y_fast = be_fast.attn_gqa(q, k, v, pos, n_head=n_head, n_kv=n_kv, head_dim=hd, window=0, state=st_fast)
            y_ref = be_ref.attn_gqa(q, k, v, pos, n_head=n_head, n_kv=n_kv, head_dim=hd, window=0, state=st_ref)
            pos0 += T
            assert y_fast.shape == y_ref.shape and y_fast.dtype == q.dtype
            max_err = (y_fast - y_ref).abs().max().item()
            assert max_err < 3e-3, f"shape={(n_head, n_kv, hd)} T={T} pos0={pos0} max_err={max_err}"
        assert "kk" in st_fast and st_fast["n"] == pos0
