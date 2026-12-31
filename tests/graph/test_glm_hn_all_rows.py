"""glm5_next: the `hn` tap (the MTP drafter's input) is produced BEFORE the head's row_select, so a prefill returns every row's tap (CPU graph structure)."""
from kyojin_core.graph import build

CFG = {"model_type": "glm5_next", "num_hidden_layers": 1, "rms_norm_eps": 1e-6, "hc_mult": 4, "hc_eps": 1e-6, "layer_types": ["linear_attention"],
       "kv_lora_rank": 8, "num_attention_heads": 2, "first_k_dense_replace": 1, "vocab_size": 16}


def test_hn_before_row_select():
    nodes = build(CFG).nodes
    ids = [n.id for n in nodes]
    assert ids.index("hc_final") < ids.index("hidden") < ids.index("head_rows")
    at = {n.id: n for n in nodes}
    assert at["hc_final"].block == "mean_streams" and at["hidden"].outs == ("hn",)
    assert at["head_rows"].block == "row_select" and at["head_rows"].ins == ("hn", "head_rows")
