"""Strict config mapping for ernie5_5_moe: every config.json key is mapped, asserted, a documented no-op or BLOCKED; anything else is a hard error.
The schema is data (weights/tables/ernie5_5_moe.json "config"), the engine is generic (graph/config_strict.py)."""
import copy
import json
import os

import pytest

from kyojin_core.graph import config_strict as C

CFG = json.load(open(os.path.join(os.path.dirname(__file__), "data", "config.json")))
S = C.schema("ernie5_5_moe")
MAPPED, ASSERT, NOOP, BLOCKED = S["mapped"], S["assert"], S["noop"], S["blocked"]


def test_schema_is_data_and_names_the_family_builder():
    assert S["builder"] == "hc_hybrid" and len(S["mapped"]) == 46 and len(S["assert"]) == 46
    assert C.schema("no_such_model_type") == {}
    with pytest.raises(C.ConfigError, match="no strict config schema"):
        C.map_config({"model_type": "no_such_model_type"})
    from kyojin_core.graph import builders
    assert "ernie5_5_moe" in builders.known()
    assert builders._family_fn("ernie5_5_moe", builders._FAMILIES).__name__ == "build_hc_hybrid"
    assert builders._family_fn("llama", builders._FAMILIES) is None


def test_real_config_maps_and_every_key_is_in_exactly_one_table():
    a = C.map_config(CFG)
    tables = [set(MAPPED), set(ASSERT), set(NOOP), set(BLOCKED)]
    for k in CFG:
        n = sum(k in t for t in tables)
        assert n == 1 or (k == "kv_lora_rank" and n == 2), (k, n)
    assert set(CFG) <= set().union(*tables)
    assert a["n_layer"] == 43 and a["layer_kind"].count("hca") == 37 and a["layer_kind"].count("mla_dsa") == 6
    assert [i for i, k in enumerate(a["layer_kind"]) if k == "mla_dsa"] == [7, 14, 21, 28, 35, 42]
    assert a["hc_post_mult"] == 2.0 and a["eps_mode"] == "outside_sqrt" and a["n_expert"] == 512 and a["top_k"] == 10
    assert a["blocked"] == ["use_attn_merger"]


def test_every_noop_has_a_reason():
    assert all(isinstance(v, str) and len(v) > 10 for v in NOOP.values())


def test_fake_extra_key_is_a_hard_error():
    c = copy.deepcopy(CFG); c["some_new_flag"] = 1
    with pytest.raises(C.ConfigError, match="some_new_flag"):
        C.map_config(c)


def test_missing_key_is_a_hard_error():
    c = copy.deepcopy(CFG); del c["hc_sinkhorn_iters"]
    with pytest.raises(C.ConfigError, match="hc_sinkhorn_iters"):
        C.map_config(c)


@pytest.mark.parametrize("k,v", [("use_vha_attention", False), ("latent_moe_use_norm", False), ("moe_split_feature_routing", False),
                                 ("tie_word_embeddings", True), ("norm_topk_prob", False), ("hidden_act", "silu"), ("num_nextn_predict_layers", 1),
                                 ("n_group", 2), ("qk_norm_type", "full"), ("moe_layer_freq", 2)])
def test_architecture_switch_value_is_a_hard_error(k, v):
    c = copy.deepcopy(CFG); c[k] = v
    with pytest.raises(C.ConfigError, match=k):
        C.map_config(c)


def test_use_attn_merger_only_true_and_reported_blocked():
    c = copy.deepcopy(CFG); c["use_attn_merger"] = False
    with pytest.raises(C.ConfigError, match="use_attn_merger"):
        C.map_config(c)
    c = copy.deepcopy(CFG); del c["use_attn_merger"]
    assert C.map_config(c)["blocked"] == []


def test_bad_quantization_and_layer_table_are_errors():
    c = copy.deepcopy(CFG); c["quantization_config"]["weight_block_size"] = [64, 64]
    with pytest.raises(C.ConfigError, match="quantization_config"):
        C.map_config(c)
    c = copy.deepcopy(CFG); c["compress_ratios"][3] = 4
    with pytest.raises(C.ConfigError, match="compress_ratios"):
        C.map_config(c)
    c = copy.deepcopy(CFG); c["n_routed_experts"] = 500
    with pytest.raises(C.ConfigError, match="n_routed_experts"):
        C.map_config(c)
