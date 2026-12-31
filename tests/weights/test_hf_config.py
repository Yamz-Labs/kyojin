"""config.json -> builder config (weights/hf_config.py): a Hugging Face pack and a GGUF of the same model give the same graph."""
import json
import os
import struct

import numpy as np
import pytest

from kyojin_core.add import wire
from kyojin_core.graph.builders import build, build_mtp
from kyojin_core.graph.config import from_gguf_meta
from kyojin_core.graph.mrope import section
from kyojin_core.weights import hf_config as HC
from kyojin_core.weights.names import TABLE_DIR, load_table

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH = os.path.join(HERE, "..", "graph")
CLASSES = np.minimum(np.arange(120818), 92619)              # a stand-in token map with the released one's length and number of classes (92620)
# the GGUF metadata; the graph fixture shortens its long arrays, so the n-gram ones come from the file and the map is the stand-in + identity
META = {**from_gguf_meta(json.load(open(os.path.join(GRAPH, "hy4_flash_meta.json")))), **json.load(open(os.path.join(HERE, "fixtures", "hy4_gguf_ngram.json"))),
        "engram.token_map": [*CLASSES.tolist(), *range(120818, 120832)]}
GGUF_NAMES = set(open(os.path.join(GRAPH, "hy4_flash_tensors.txt")).read().split("\n")) - {""}
LUT = "model.layers.1.engram_layer.lookup_table"


def hy4():
    """the released config, with the token map read_tensors adds"""
    c = json.load(open(os.path.join(HERE, "fixtures", "hy41_flash_config.json")))
    return dict(c, engram_token_map=CLASSES)


def canon(names, family):
    t = load_table(family)
    return {t.map("gguf", n) or n for n in names}


def f32(x):
    """GGUF metadata holds f32 floats, config.json decimal ones"""
    if isinstance(x, float):
        return float(np.float32(x))
    if isinstance(x, (list, tuple)):
        return [f32(y) for y in x]
    return {k: f32(v) for k, v in x.items()} if isinstance(x, dict) else x


def same_graph(gguf, hf, family):
    t = load_table(family)
    # a config.json with mrope sections adds the rope_pos input; llama.cpp's metadata of that model carries none
    assert (gguf.inputs + (("rope_pos",) if section(hf.config) else ()), gguf.outputs, len(gguf.nodes)) == (hf.inputs, hf.outputs, len(hf.nodes))
    assert f32(gguf.states) == f32(hf.states)
    for a, b in zip(gguf.nodes, hf.nodes):
        assert (a.id, a.block, a.ins, a.outs, a.state) == (b.id, b.block, b.ins, b.outs, b.state)
        assert f32(a.params) == f32(b.params), a.id
        assert {r: t.map("gguf", n) for r, n in a.weights.items()} == b.weights, a.id


@pytest.mark.parametrize("flat", [True, False])
def test_hy4_config_json_gives_the_gguf_graph(flat):
    c = hy4()
    c = dict(wire.flatten_config(c), model_type=c["model_type"]) if flat else c
    same_graph(build(META, GGUF_NAMES), build(c, canon(GGUF_NAMES, "hy4")), "hy4")


def test_an_absent_optional_tensor_is_seen_through_the_canonical_names():
    left = {n for n in GGUF_NAMES if not n.startswith("blk.0.indexer")}
    same_graph(build(META, left), build(hy4(), canon(left, "hy4")), "hy4")


def test_no_mtp_graph_when_the_config_declares_none():
    assert build_mtp(hy4(), canon(GGUF_NAMES, "hy4")) is None


DS_HF = {"model_type": "deepseek_v2", "num_hidden_layers": 3, "hidden_size": 64, "rms_norm_eps": 1e-6, "num_attention_heads": 4, "kv_lora_rank": 32, "q_lora_rank": 16,
         "qk_rope_head_dim": 8, "qk_nope_head_dim": 8, "v_head_dim": 16, "first_k_dense_replace": 1, "n_routed_experts": 8, "num_experts_per_tok": 2, "scoring_func": "sigmoid", "vocab_size": 100,
         "routed_scaling_factor": 2.5, "norm_topk_prob": False, "rope_theta": 10000}
DS_GGUF = {"model_type": "deepseek2", "block_count": 3, "embedding_length": 64, "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": 4,
           "attention.kv_lora_rank": 32, "rope.dimension_count": 8, "attention.key_length_mla": 16, "attention.value_length_mla": 16, "leading_dense_block_count": 1, "expert_count": 8, "expert_used_count": 2,
           "expert_gating_func": 2, "vocab_size": 100, "expert_weights_scale": 2.5, "expert_weights_norm": False, "rope.freq_base": 10000.0}


def test_a_family_with_ordinary_keys_only_needs_no_rule():
    names = {"token_embd.weight", "output_norm.weight", "output.weight"}
    for i in range(3):
        names |= {f"blk.{i}.{s}.weight" for s in ("attn_q_a", "attn_q_a_norm", "attn_q_b")} | ({f"blk.{i}.ffn_gate_inp.weight", f"blk.{i}.ffn_gate_shexp.weight"} if i else set())
    assert set(load_table("deepseek2").spec["builder_config"]["map"]) == {"expert_gating_func", "attention.key_length_mla", "attention.value_length_mla"}
    same_graph(build(DS_GGUF, names), build(dict(DS_HF, model_type="deepseek2"), canon(names, "deepseek2")), "deepseek2")


def test_gguf_metadata_is_never_translated():
    assert HC.needs_map(META) is None and HC.needs_map(DS_GGUF) is None


@pytest.mark.parametrize("edit, word", [
    ({"gated_mla": False}, "gated_mla"), ({"swa_v_head_dim": 128}, "swa_v_head_dim"), ({"compressed_indexer_key_pooling": "max"}, "key_pooling"),
    ({"layer_types": ["linear_attention"] * 42}, "linear_attention"), ({"engram_n_embed_per_ngram": 770}, "engram_n_embed_per_ngram"), ({"engram_seed": 7}, "engram_seed")])
def test_another_architecture_is_refused_by_name(edit, word):
    with pytest.raises(HC.ConfigMapError, match=word):
        build(dict(wire.flatten_config(hy4()), **edit))


def test_a_missing_key_or_token_map_is_refused_by_name():
    c = wire.flatten_config(hy4())
    with pytest.raises(HC.ConfigMapError, match="hc_mult"):
        build({k: v for k, v in c.items() if k != "hc_mult"})
    with pytest.raises(HC.ConfigMapError, match="token map"):
        build({k: v for k, v in c.items() if k != "engram_token_map"})


def _pack(d, index):
    lut = CLASSES.astype("<i4")
    hdr = json.dumps({"other": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}, LUT: {"dtype": "I32", "shape": [len(lut)], "data_offsets": [4, 4 + lut.nbytes]}}).encode()
    (d / "a.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 4 + lut.tobytes())
    (d / "config.json").write_text(json.dumps({k: v for k, v in hy4().items() if k != "engram_token_map"}))
    if index:
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {LUT: "a.safetensors"}}))


@pytest.mark.parametrize("index", [True, False])
@pytest.mark.parametrize("mlx_path", [True, False])
def test_both_loading_paths_read_the_token_map_from_the_pack(tmp_path, index, mlx_path):
    from kyojin_core.weights.pack_descriptor import PackDescriptor
    _pack(tmp_path, index)
    cfg = PackDescriptor.from_path(str(tmp_path), config_json_first=mlx_path).graph_cfg()
    same_graph(build(META, GGUF_NAMES), build(cfg, canon(GGUF_NAMES, "hy4")), "hy4")


def test_the_rules_are_well_formed():
    fields = {"value", "key", "map", "add", "div", "ngram", "sum", "default"}
    tabs = [load_table(f[:-5]) for f in sorted(os.listdir(TABLE_DIR)) if f.endswith(".json")]
    specs = [t.spec["builder_config"] for t in tabs if "builder_config" in t.spec]
    assert len(specs) >= 2
    for s in specs:
        assert set(s) <= {"map", "skip", "require", "tensors"} and set(s.get("skip", ())) <= set(HC.shared()["map"])
        for dst, r in s["map"].items():
            assert HC.shared()["map"].get(dst) != r, f"{dst}: already in the shared vocabulary"
            assert isinstance(r, str) or set(r) <= fields


def test_an_absent_router_score_is_the_family_s_default_not_the_builder_s():
    """GLM-4.7-Flash names no scoring_func: its router is a sigmoid, the builder's fallback is a softmax"""
    c = {k: v for k, v in DS_HF.items() if k != "scoring_func"}
    assert HC.apply(dict(c, model_type="glm4_moe_lite"), load_table("deepseek2"))["expert_gating_func"] == 2


@pytest.mark.parametrize("edit, word", [({"n_group": 8}, "n_group"), ({"rope_scaling": {"type": "yarn", "factor": 40}}, "yarn")])
def test_a_setting_the_builder_does_not_apply_is_refused(edit, word):
    with pytest.raises(ValueError, match=word):
        build(dict(DS_HF, model_type="glm4_moe_lite", **edit), None)


@pytest.mark.parametrize("mt", ["llama", "qwen2", "qwen3", "mistral", "lfm2"])
@pytest.mark.parametrize("rope", ["llama3", "yarn", "linear", "default"])
def test_a_context_extension_is_refused_never_ignored(mt, rope):
    c = {"model_type": mt, "num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 96, "vocab_size": 100,
         "rms_norm_eps": 1e-6, "rope_parameters": {"rope_type": rope, "factor": 8.0, "rope_theta": 10000.0}}
    if rope == "default":
        assert build(c, None).nodes
        return
    with pytest.raises(ValueError, match=rope):
        build(c, None)
