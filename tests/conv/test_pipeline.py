"""CPU-only unit & integration tests for V2.1 unified conversion + decensor pipeline
and generic `kyojin_core.ablit` support for wide-residual (`stream_write`) graphs."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from kyojin_core import ablit
from kyojin_core.graph.builders.wide_stream_hybrid import build_mistral_large5
from tools.conv import pipeline


def _tiny_mistral5_cfg(dim: int = 32) -> dict:
    return {
        "dim": dim,
        "norm_eps": 1e-5,
        "n_heads": 2,
        "n_kv_heads": 1,
        "head_dim": 16,
        "vocab_size": 128,
        "nope": "nope",
        "hybrid_layer_pattern": "ME*-",
        "squared_relu_tanh_clamp_scale": 16.0,
        "gdp": {
            "n_qk_heads": 2,
            "n_v_heads": 2,
            "qk_head_dim": 16,
            "v_head_dim": 16,
            "conv_kernel_size": 4,
            "num_householder": 2,
            "output_gate": "mamba2",
        },
        "moe": {
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "routed_scale": 1.0,
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "router_bias_space": "score",
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3,
                "retention": {"max_forget": 0.5},
            }
        },
    }


def _save_st(path: str, arrays: dict[str, np.ndarray]) -> None:
    from safetensors.numpy import save_file
    save_file(arrays, path)


def _load_st(path: str) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file
    return load_file(path)


def test_ablit_mistral_large5_sites_and_writers():
    g = build_mistral_large5(_tiny_mistral5_cfg(32))
    st = ablit.sites(g)
    assert [(L, k) for L, k, _ in st] == [(0, "attn"), (0, "mlp"), (1, "attn"), (1, "mlp")]
    outs = ablit.layer_out_nodes(g)
    assert len(outs) == 2

    m = ablit.manifest(g, [1.0, 1.0], [1.0, 1.0])
    by_site = {(x["layer"], x["kind"]): x["writers"] for x in m}
    assert by_site[(0, "attn")] == ["layers.0.attention.wo.weight"]
    assert by_site[(0, "mlp")] == [
        "layers.0.routed_expert_up_proj.weight",
        "layers.0.shared_experts.w2.weight",
    ]
    assert by_site[(1, "attn")] == ["layers.2.attention.wo.weight"]
    assert by_site[(1, "mlp")] == ["layers.3.ffn.ffn.w2.weight"]


def test_pipeline_inspect_mistral_mxfp4_and_qwen_bf16(tmp_path):
    # 1. Mistral 5 native MXFP4
    m_dir = tmp_path / "mistral5_tiny"
    m_dir.mkdir()
    (m_dir / "params.json").write_text(json.dumps(_tiny_mistral5_cfg(32)))
    _save_st(str(m_dir / "consolidated-00001.safetensors"), {
        "layers.0.attention.wo.weight": np.zeros((32, 32), dtype=np.float16),
        "layers.0.experts.w1_weight": np.zeros((4, 16, 16), dtype=np.uint8),
        "layers.0.experts.w1_qscale_weight": np.ones((4, 16, 1), dtype=np.uint8),
    })
    info = pipeline.inspect_model(str(m_dir), target="all")
    assert info["family"] == "mistral_large5"
    assert info["weight_format"] == "mxfp4"
    assert info["experts"] == 4
    assert info["fit"]["mac"]["recommended_action"] == "native_direct"

    # 2. Qwen3.5 BF16-like
    q_dir = tmp_path / "qwen_tiny"
    q_dir.mkdir()
    (q_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5",
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "vocab_size": 128,
    }))
    _save_st(str(q_dir / "model.safetensors"), {
        "model.layers.0.self_attn.o_proj.weight": np.zeros((32, 32), dtype=np.float16),
    })
    qinfo = pipeline.inspect_model(str(q_dir), target="mac")
    assert qinfo["family"] == "qwen3_5"
    assert qinfo["fit"]["mac"]["recommended_action"] == "native_bf16"


def test_pipeline_run_sidecar_and_verify(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_tiny_mistral5_cfg(16)))
    _save_st(str(src / "consolidated-00001.safetensors"), {
        "layers.0.attention.wo.weight": np.ones((16, 16), dtype=np.float32),
    })

    spec_path = tmp_path / "ablit.json"
    r = np.zeros((1, 16), dtype=np.float32)
    r[0, 0] = 1.0
    _save_st(str(spec_path) + ".safetensors", {"R": r})
    spec_path.write_text(json.dumps({
        "hidden": 16, "n_layers": 2, "attn_w": [1.0, 0.0], "mlp_w": [0.0, 0.0],
    }))

    out = tmp_path / "out_sidecar"
    rc = pipeline.main([
        "run", str(src), str(out), "--target", "mac",
        "--decensor", "sidecar", "--ablit-spec", str(spec_path),
    ])
    assert rc == 0
    assert pipeline.verify_pack(str(out))["ok"] is True

    # Tampering with sidecar must fail verify
    (out / "decensor" / "ablit.json").write_text(json.dumps({
        "hidden": 16, "n_layers": 2, "attn_w": [2.0, 0.0], "mlp_w": [0.0, 0.0],
    }))
    v = pipeline.verify_pack(str(out))
    assert v["ok"] is False
    assert any("signature mismatch" in e for e in v["errors"])


def test_pipeline_run_fold_math_exact(tmp_path):
    rng = np.random.default_rng(7)
    D = 16
    g = build_mistral_large5(_tiny_mistral5_cfg(D))

    src = tmp_path / "src_fold"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_tiny_mistral5_cfg(D)))
    W_attn = rng.standard_normal((D, D)).astype(np.float32)
    W_moe_up = rng.standard_normal((D, 8)).astype(np.float32)
    W_shared = rng.standard_normal((D, 8)).astype(np.float32)
    _save_st(str(src / "consolidated-00001.safetensors"), {
        "layers.0.attention.wo.weight": W_attn,
        "layers.0.routed_expert_up_proj.weight": W_moe_up,
        "layers.0.shared_experts.w2.weight": W_shared,
    })

    R = rng.standard_normal((1, D)).astype(np.float32)
    R /= np.linalg.norm(R, axis=-1, keepdims=True)
    spec_path = tmp_path / "ablit_v2.json"
    _save_st(str(spec_path) + ".safetensors", {"R": R})
    attn_w, mlp_w = [1.0, 0.0], [0.75, 0.0]
    spec_path.write_text(json.dumps({
        "format": ablit.FORMAT,
        "hidden": D,
        "n_layers": 2,
        "attn_w": attn_w,
        "mlp_w": mlp_w,
        "sites": ablit.manifest(g, attn_w, mlp_w),
    }))

    out = tmp_path / "out_fold"
    rc = pipeline.main([
        "run", str(src), str(out), "--target", "mac", "--format", "bf16",
        "--decensor", "fold", "--ablit-spec", str(spec_path),
    ])
    assert rc == 0
    assert pipeline.verify_pack(str(out))["ok"] is True

    # Source weights must remain untouched (copied before in-place shard fold)
    orig = _load_st(str(src / "consolidated-00001.safetensors"))
    np.testing.assert_allclose(orig["layers.0.attention.wo.weight"], W_attn, atol=0)

    # Folded weights must match runtime projection: y_fold == y - w * (y R^T) R
    folded = _load_st(str(out / "consolidated-00001.safetensors"))
    x = rng.standard_normal((4, D)).astype(np.float32)
    y_ref = x @ W_attn.T
    y_hook = y_ref - 1.0 * ((y_ref @ R.T) @ R)
    y_fold = x @ folded["layers.0.attention.wo.weight"].T
    np.testing.assert_allclose(y_fold, y_hook, atol=1e-5)

    x_m = rng.standard_normal((4, 8)).astype(np.float32)
    y_m_ref = x_m @ W_moe_up.T
    y_m_hook = y_m_ref - 0.75 * ((y_m_ref @ R.T) @ R)
    y_m_fold = x_m @ folded["layers.0.routed_expert_up_proj.weight"].T
    np.testing.assert_allclose(y_m_fold, y_m_hook, atol=1e-5)


def test_pipeline_gate_pass_and_fail(tmp_path):
    src = tmp_path / "src_gate"
    src.mkdir()
    (src / "params.json").write_text(json.dumps(_tiny_mistral5_cfg(16)))
    _save_st(str(src / "model.safetensors"), {"layers.0.attention.wo.weight": np.zeros((16, 16), dtype=np.float16)})

    # Build deterministic approx_eval OFF/ON JSONs (20 items)
    def _mk_eval(correct_flags):
        return {
            "config": {"n": len(correct_flags), "seed": 42, "needle_tokens": 1500},
            "rows": [
                {"id": i, "family": "expr", "expected": i, "got": i if ok else -1,
                 "correct": ok, "text": f"ANSWER: {i if ok else -1}", "error": ""}
                for i, ok in enumerate(correct_flags)
            ],
        }

    off_p = tmp_path / "off.json"
    on_ok_p = tmp_path / "on_ok.json"
    on_bad_p = tmp_path / "on_bad.json"
    off_p.write_text(json.dumps(_mk_eval([True] * 20)))
    on_ok_p.write_text(json.dumps(_mk_eval([True] * 20)))
    on_bad_p.write_text(json.dumps(_mk_eval([True] * 12 + [False] * 8)))

    out_ok = tmp_path / "out_ok"
    rc_ok = pipeline.main([
        "run", str(src), str(out_ok), "--target", "mac",
        "--gate-off", str(off_p), "--gate-on", str(on_ok_p),
    ])
    assert rc_ok == 0
    assert pipeline.verify_pack(str(out_ok))["ok"] is True

    out_bad = tmp_path / "out_bad"
    rc_bad = pipeline.main([
        "run", str(src), str(out_bad), "--target", "mac",
        "--gate-off", str(off_p), "--gate-on", str(on_bad_p),
    ])
    assert rc_bad == 2
    assert pipeline.verify_pack(str(out_bad))["ok"] is False
