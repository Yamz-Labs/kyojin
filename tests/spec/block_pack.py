"""Tiny random block-drafter packs (DFlash2 and speculators DSpark formats) built with numpy only, so MLX and torch read the SAME bytes
(tests/spec/test_torch_block_drafter.py, tools/gen_block_drafter_fixture.py). Deterministic: numpy default_rng(seed)."""
import json

import numpy as np

D, V, NL = 64, 300, 3
BB = {"hidden_size": D, "intermediate_size": 128, "num_hidden_layers": NL, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
      "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "vocab_size": V, "max_position_embeddings": 4096}


def _r(rs, *s, sc=0.2):
    return (rs.standard_normal(s) * sc).astype(np.float32)


def _layers(rs, w, conv):
    for i in range(NL):
        p = f"layers.{i}."
        w |= {p + "input_layernorm.weight": 1 + _r(rs, D), p + "post_attention_layernorm.weight": 1 + _r(rs, D), p + "self_attn.q_proj.weight": _r(rs, 64, D),
              p + "self_attn.k_proj.weight": _r(rs, 32, D), p + "self_attn.v_proj.weight": _r(rs, 32, D), p + "self_attn.o_proj.weight": _r(rs, D, 64),
              p + "self_attn.q_norm.weight": 1 + _r(rs, 16), p + "self_attn.k_norm.weight": 1 + _r(rs, 16), p + "mlp.gate_proj.weight": _r(rs, 128, D),
              p + "mlp.up_proj.weight": _r(rs, 128, D), p + "mlp.down_proj.weight": _r(rs, D, 128)}
        if conv:
            for c in ("attention_conv", "mlp_conv"):
                w |= {f"{p}{c}.base_kernel": _r(rs, 2, 2, D), f"{p}{c}.kernel_projection.weight": _r(rs, 2 * 2 * (D // 16), D)}
    return w


def _save(path, cfg, w):
    from safetensors.numpy import save_file
    with open(path / "config.json", "w") as f:
        json.dump(cfg, f)
    save_file({k: np.ascontiguousarray(v) for k, v in w.items()}, str(path / "model.safetensors"))


def dflash_pack(path, window, seed=0):
    """dflash format: grouped dynamic convs + candidate selector, target embedding / lm_head (returned: table [V, D], head [V, D])"""
    rs = np.random.default_rng(seed)
    cfg = dict(BB, architectures=["DFlash2DraftModel"], model_type="qwen3", layer_types=["sliding_attention", "full_attention", "sliding_attention"],
               sliding_window=window, is_causal=False, block_size=6, num_target_layers=4,
               dflash_config={"block_size": 6, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": V - 1, "selector_rank": 8, "selector_top_k": 5,
                              "target_layer_ids": [1, 3]})
    w = {"fc.weight": _r(rs, D, 2 * D), "hidden_norm.weight": 1 + _r(rs, D), "norm.weight": 1 + _r(rs, D),
         "candidate_selector.hidden_projection.weight": _r(rs, 8, D), "candidate_selector.predecessor_codebook": _r(rs, V, 8, sc=1.0),
         "candidate_selector.successor_codebook": _r(rs, V, 8, sc=1.0)}
    _layers(rs, w, conv=True)
    _save(path, cfg, w)
    return _r(rs, V, D, sc=1.0), _r(rs, V, D)


def dflash_gguf(src, path, **over):
    """the dflash pack of directory `src` as one .gguf file, names and keys as the published converters write them"""
    from safetensors.numpy import load_file
    from kyojin_core.spec import block_draft as BD
    from tests.weights.foreign_synth import write_gguf
    c, w = json.loads((src / "config.json").read_text()), load_file(str(src / "model.safetensors"))
    df, a = c["dflash_config"], "dflash."
    kv = {"general.architecture": "dflash", a + "block_count": NL, a + "embedding_length": D, a + "attention.head_count": c["num_attention_heads"],
          a + "attention.head_count_kv": c["num_key_value_heads"], a + "attention.key_length": c["head_dim"], a + "attention.causal": False,
          a + "attention.layer_norm_rms_epsilon": c["rms_norm_eps"], a + "rope.freq_base": c["rope_theta"], a + "attention.sliding_window": c["sliding_window"],
          a + "attention.sliding_window_pattern": [int(t == "sliding_attention") for t in c["layer_types"]], a + "block_size": BD.describe(c)["block"],
          a + "target_layers": [t + 1 for t in df["target_layer_ids"]], a + "selector_top_k": df.get("selector_top_k", 16),
          a + "conv_group_size": df.get("conv_group_size", 16), "tokenizer.ggml.mask_token_id": df["mask_token_id"], **over}
    files = [f"{n}.weight" for n in BD._GGUF_NAMES]
    files += [f"blk.{i}.{n}" for i in range(NL) for n in ([f"{k}.weight" for k in BD._GGUF_LAYER] + ["attn_conv_base", "ffn_conv_base"])]
    ts = []
    for n in files:
        v = w.pop(BD.gguf_name(n), None)
        v = w.pop(BD.gguf_name(n).removesuffix(".weight"), None) if v is None else v
        if v is not None:
            ts.append((n, v.shape[::-1], "F32", v))
    assert not w, sorted(w)
    write_gguf(path, kv, ts)


def speculators_pack(path, window, seed=1):
    """speculators DSpark format: own embedding / lm_head, causal sliding layers, sample_from_anchor, vanilla Markov head"""
    rs = np.random.default_rng(seed)
    tl = dict(BB, model_type="qwen3", layer_types=["sliding_attention"] * NL, sliding_window=window)
    cfg = {"architectures": ["DSparkDraftModel"], "speculators_model_type": "dspark", "transformer_layer_config": tl, "aux_hidden_state_layer_ids": [2, 4],
           "block_size": 5, "mask_token_id": V - 1, "sample_from_anchor": True, "sliding_window_non_causal": False, "markov_head_type": "vanilla",
           "draft_vocab_size": V}
    w = {"fc.weight": _r(rs, D, 2 * D), "hidden_norm.weight": 1 + _r(rs, D), "norm.weight": 1 + _r(rs, D), "embed_tokens.weight": _r(rs, V, D, sc=1.0),
         "lm_head.weight": _r(rs, V, D), "markov_head.markov_w1.weight": _r(rs, V, 8, sc=1.0), "markov_head.markov_w2.weight": _r(rs, V, 8, sc=1.0)}
    _layers(rs, w, conv=False)
    _save(path, cfg, w)


# the parity scenario: (pack, window, feeds [(T rows of context, anchor)]); context rows from default_rng(7), [T, 2 * D] fp32
SCENARIOS = {"dflash": (dflash_pack, 12, ((20, 7), (4, 9), (1, 11), (9, 13))), "speculators": (speculators_pack, 12, ((9, 17), (3, 21), (14, 5)))}


def contexts(name):
    rs = np.random.default_rng(7)
    return [(rs.standard_normal((T, 2 * D)).astype(np.float32), a) for T, a in SCENARIOS[name][2]]
