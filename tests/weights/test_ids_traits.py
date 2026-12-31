"""weights/ids/traits: the config keys an external model id implies are filled in once, as ordinary keys; a key the config
carries wins; the config parser and the graph builders read keys only."""
from kyojin_core.weights.ids.traits import implied


def test_an_id_fills_only_the_keys_its_config_leaves_unsaid():
    assert implied({"model_type": "qwen3"})["use_qk_norm"] is True
    assert implied({"model_type": "qwen3_moe", "use_qk_norm": False})["use_qk_norm"] is False
    assert implied({"model_type": "gpt_oss"})["attention_sinks"] is True
    assert implied({"model_type": "qwen2"})["attention_bias"] is True
    assert "attention_bias" not in implied({"model_type": "qwen2", "qkv_bias": False})          # an alias counts as said
    assert implied({"model_type": "mixtral"})["expert_weights_norm"] is True
    c = {"model_type": "some_new_model"}
    assert implied(c) is c                                                                      # nothing implied: same dict


def test_idempotent_and_the_input_is_not_mutated():
    a = {"model_type": "qwen3_vl_moe", "text_config": {"hidden_size": 8}}
    b = implied(a)
    assert a == {"model_type": "qwen3_vl_moe", "text_config": {"hidden_size": 8}}
    assert implied(b) == b


def test_a_wrapper_text_config_gets_the_keys_of_its_own_model_type():
    b = implied({"model_type": "llava", "text_config": {"model_type": "qwen2"}})
    assert b["text_config"]["attention_bias"] is True and "attention_bias" not in b
    b = implied({"model_type": "qwen3_vl", "text_config": {"hidden_size": 8}})
    assert b["text_config"] == {"hidden_size": 8, "use_qk_norm": True}                         # the wrapper's id, no model_type added


def test_parse_config_reads_keys_not_ids():
    from kyojin_core.config import parse_config
    base = {"num_hidden_layers": 1, "hidden_size": 64, "num_attention_heads": 4, "vocab_size": 10}
    a = parse_config({**base, "model_type": "qwen3"}).layers[0].attn
    assert a.qk_norm and not a.sinks and not a.bias
    a = parse_config({**base, "model_type": "some_new_model", "use_qk_norm": True, "attention_sinks": True}).layers[0].attn
    assert a.qk_norm and a.sinks


def test_rope_type_folds_id_spellings():
    from kyojin_core.weights.ids.traits import rope_type
    assert rope_type({"type": "deepseek_yarn"}) == "yarn" == rope_type({"rope_type": "yarn"})
    assert rope_type(None) is None and rope_type({"rope_type": "linear"}) == "linear"


def test_mtp_head_apart_is_a_key_a_pack_can_also_carry():
    assert implied({"model_type": "glm5_next"})["mtp_head_apart"] is True
    assert implied({"model_type": "any_new", "mtp_head_apart": True})["mtp_head_apart"] is True
    assert "mtp_head_apart" not in implied({"model_type": "deepseek_v3"})


def test_gguf_rope_layout_is_a_key():
    assert implied({"model_type": "llama"})["gguf_rope_norm"] is True
    assert "gguf_rope_norm" not in implied({"model_type": "qwen3moe"})


def test_whole_row_qk_norm():
    """one RMS over all the heads of a row where the id implies it, else one per head"""
    from kyojin_core.graph import builders
    c = {"block_count": 1, "embedding_length": 64, "attention.layer_norm_rms_epsilon": 1e-5, "attention.head_count": 4, "vocab_size": 32}
    names = {"token_embd.weight", "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"}
    for mt, block in (("olmoe", "rmsnorm"), ("qwen3moe", "head_norm_clip")):
        g = builders.build({**c, "model_type": mt}, names)
        assert [n.block for n in g.nodes if "blk.0.attn_q_norm.weight" in n.weights.values()] == [block]


def test_serving_facts_by_id_spelling_and_scope():
    from kyojin_core.weights.ids.traits import serving
    assert serving("qwen3.5")["norm_bias"] == 1.0 and serving("qwen3_5_moe_text")["kernel_row"] == "exl3_gdn_gqa"
    assert serving("qwen3_5")["serve_profile"] == "gdn_dense_lr4096" and "serve_profile" not in serving("qwen3_5_moe")
    assert serving("llama")["exl3_only"] is True and serving("glm4_moe") == {}


def test_kv_gate_q8_mla_rows():
    """the torch q8 MLA latent gate data: passed ids carry q8, other rows of the same id keep their keys, an ungated id has none"""
    from kyojin_core.engine.ctx_plan import gate_formats
    from kyojin_core.weights.ids.traits import serving
    assert gate_formats("glm5_next") == ("q8",) and gate_formats("ernie5_5_moe") == ("q8",)
    assert serving("ernie5_5_moe")["loader"] == "hc_hybrid_exl3"
    assert gate_formats("glm4_moe") == () and gate_formats("deepseek_v3") == ()
