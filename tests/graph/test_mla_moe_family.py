"""The generic MLA-MoE builder (graph/builders/mla_moe.py) emits, for every config of its family, the exact graph the per-model builders
emitted before they were folded into it (deepseek2 / deepseek3 / glm4_moe_lite: the former mla_moe; hy_v4_flash trunk + nextn MTP layer: the
former builders/hy4.py; deepseek_v41: the former hf_hybrid.build_deepseek_v41), pinned by a digest of every node (id, block, ins, outs, params in order, weights, state, tags), the states and the config.
Digests measured on c310dfc6 (before the fold); the deepseek_v41 ones after the head collapse got its own row_select on `pre` (node head_pre; before it, after the rename attn_dsv4 -> attn_mla_dsa, engram_dsv -> engram_qk,
state key "dsv4" -> "mla_dsa": identical to c310dfc6 once those three names are mapped back). ds41_full / ds41_alias_text moved again when
the engram state spec got "image_token_id" (graph.spec.ImageRule.cut); without that key they are the previous digests."""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from kyojin_core.graph.builders import build, build_mtp
from kyojin_core.graph.config import from_gguf_meta

HERE = os.path.dirname(__file__)
HY_META = json.load(open(os.path.join(HERE, "hy4_flash_meta.json")))
HY_TENSORS = set(open(os.path.join(HERE, "hy4_flash_tensors.txt")).read().split("\n"))
DS = {"model_type": "deepseek2", "block_count": 3, "embedding_length": 64, "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": 4,
      "attention.kv_lora_rank": 32, "rope.dimension_count": 8, "leading_dense_block_count": 1, "expert_count": 8, "expert_used_count": 2,
      "expert_gating_func": 2, "vocab_size": 100}

DS41_NAMES = set(open(os.path.join(HERE, "ds41_logical.txt")).read().split("\n"))
DS41 = {"num_hidden_layers": 43, "compress_ratios": [0, 0] + [4, 128] * 20 + [0], "sliding_window": 128, "num_attention_heads": 64, "head_dim": 512,
        "qk_rope_head_dim": 64, "rms_norm_eps": 1e-6, "hc_mult": 4, "hc_eps": 1e-6, "hc_sinkhorn_iters": 20, "num_experts_per_tok": 6, "n_routed_experts": 384,
        "routed_scaling_factor": 1.5, "swiglu_limit": 10.0, "vocab_size": 129280, "engram_layer_ids": [1, 14], "engram_num_embeddings": [11, 13],
        "engram_max_ngram_size": 3, "engram_vocab_size": 64, "engram_n_heads": 2, "engram_head_dim": 4, "engram_pad_token_id": 0, "engram_compressed_vocab_size": 32}


def _ds_tensors(n, qa=(0, 2), bias=(1,), shexp=(1,), moe=(1, 2)):
    t = {"token_embd.weight", "output_norm.weight", "output.weight"}
    for i in range(n):
        L = f"blk.{i}"
        t |= {f"{L}.attn_q_a.weight", f"{L}.attn_q_a_norm.weight", f"{L}.attn_q_b.weight"} if i in qa else {f"{L}.attn_q.weight"}
        t |= {f"{L}.exp_probs_b.bias"} if i in bias else set()
        t |= {f"{L}.ffn_gate_shexp.weight"} if i in shexp else set()
        t |= {f"{L}.ffn_gate_inp.weight"} if i in moe else set()
    return t


def _digest(g) -> str:
    d = {"mt": g.model_type, "ins": list(g.inputs), "outs": list(g.outputs), "cfg": repr(sorted(g.config.items(), key=lambda kv: kv[0])),
         "states": repr(list(g.states.items())),
         "nodes": [repr((n.id, n.block, n.ins, n.outs, list(n.params.items()), list(n.weights.items()), n.state, n.tags)) for n in g.nodes]}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


_HY = from_gguf_meta(HY_META)
CASES = {
    "ds_none": (lambda: build(DS), "a8e853045b38acb0"),
    "ds_tensors": (lambda: build(DS, _ds_tensors(3)), "bf5b14932906b9ae"),
    "ds_glm_lite": (lambda: build({**DS, "model_type": "glm4_moe_lite", "expert_gating_func": 1, "expert_weights_scale": 1.8, "rope.freq_base": 1e6},
                                  _ds_tensors(3, qa=(), bias=(1, 2))), "fee0509a50668a77"),
    "ds3": (lambda: build({**DS, "model_type": "deepseek3", "block_count": 4, "leading_dense_block_count": 2}, _ds_tensors(4, moe=(2, 3), shexp=(2, 3))),
            "497acd1e6578b384"),
    "hy_tensors": (lambda: build(_HY, HY_TENSORS), "64f26ea89990430f"),
    "hy_none": (lambda: build(_HY), "64f26ea89990430f"),
    "hy_no_idx0": (lambda: build(_HY, {t for t in HY_TENSORS if not t.startswith("blk.0.indexer")}), "c48ede15e9a342e1"),
    "hy_mtp_tensors": (lambda: build_mtp(_HY, HY_TENSORS), "f52322e0a9452d03"),
    "hy_mtp_none": (lambda: build_mtp(_HY), "f52322e0a9452d03"),
    "ds41_names": (lambda: build({"model_type": "deepseek_v41"}, DS41_NAMES), "eca90464b6b50e17"),
    "ds41_full": (lambda: build({"model_type": "deepseek_v41", **DS41}, DS41_NAMES), "9fe1062d7565242e"),
    "ds41_alias_text": (lambda: build({"model_type": "ds41", "text_config": {**DS41, "num_hidden_layers": 4}}), "eb622e5db5c87062"),
    "ds41_none": (lambda: build({"model_type": "deepseek_v41", "num_hidden_layers": 3}), "496d9ec71d5343f8"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_mla_moe_family_graph_unchanged(case):
    fn, want = CASES[case]
    assert _digest(fn()) == want


def test_no_mtp_layer_without_a_registered_builder():
    assert build_mtp(DS) is None


def test_trunk_excludes_the_nextn_blocks():
    g = build({**DS, "block_count": 4, "nextn_predict_layers": 1})
    assert sum(n.block == "attn_mla" for n in g.nodes) == 3


def test_head_rows_cut_every_input_of_the_head_collapse():
    """the last collapse weighs the head rows' streams with those rows' weights: a `pre` left on all rows broadcasts one head row over a whole
    prompt slice (one lane: the head computed on every row) and cannot be cut by the walker once head_rows is freed (several lanes: the pass failed)"""
    g = build({"model_type": "deepseek_v41", **DS41}, DS41_NAMES)
    made = {o: n for n in g.nodes for o in n.outs}
    ins = next(n for n in g.nodes if n.id == "hc_final").ins
    assert [(made[v].block, made[v].ins[1]) for v in ins] == [("row_select", "head_rows")] * 2
