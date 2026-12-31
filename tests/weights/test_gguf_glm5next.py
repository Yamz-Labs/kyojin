"""glm5-next (GLM-5.3-Flash) GGUF: the vendored V1 kyojin-mac row (weights/ids/gguf_arch, foreign_glm_gguf port) through the glm name table.
Synthetic gates (always run): every GGUF kind of a KDA block, an MLA + DSA block and the top tensors reaches the canonical name the glm5_next builder binds;
the nextn block is skipped; ssm_a carries the a_log transform only; the config from the metadata matches the class keys; the MLA sublayer binds the split
absorb pair (k_b / v_b) when the pack carries it and the HF kv_b otherwise.
Real-header gate (skipped when the file is absent): the Unsloth UD-IQ3_XXS shard set builds the glm5_next graph with every bound weight present."""
import os

import pytest

from kyojin_core.graph import builders
from kyojin_core.weights import gguf_foreign as GX
from kyojin_core.weights.ids import gguf_arch as FN
from kyojin_core.weights.names import family_for_gguf_arch, load_table

ARCH = "glm5-next"
REAL = os.environ.get("KYOJIN_GLM5N_GGUF", "/models/glm53flash_gguf_ud_iq3xxs/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf")
N, NX = 4, 1                                         # 4 trunk blocks (0, 1 KDA; 2, 3 MLA) + 1 nextn block
HKV = [0, 0, 1, 1, 1]


def _kv():
    p = ARCH + "."
    return {"general.architecture": ARCH, p + "block_count": N + NX, p + "nextn_predict_layers": NX, p + "context_length": 4096, p + "embedding_length": 64,
            p + "feed_forward_length": 128, p + "expert_feed_forward_length": 32, p + "attention.head_count": 4, p + "attention.head_count_kv": HKV,
            p + "attention.layer_norm_rms_epsilon": 1e-5, p + "expert_count": 8, p + "expert_used_count": 2, p + "expert_shared_count": 1,
            p + "expert_weights_scale": 2.5, p + "expert_weights_norm": True, p + "expert_gating_func": 2, p + "vocab_size": 96,
            p + "attention.q_lora_rank": 32, p + "attention.kv_lora_rank": 16, p + "rope.dimension_count": 0, p + "attention.key_length_mla": 8,
            p + "attention.value_length_mla": 8, p + "ssm.conv_kernel": 4, p + "kda.head_dim": 16, p + "kda.gate_lower_bound": -5.0,
            p + "attention.indexer.head_count": 2, p + "attention.indexer.key_length": 16, p + "attention.indexer.top_k": 64, p + "attention.indexer.kpool": 4,
            p + "hyper_connection.count": 4, p + "hyper_connection.sinkhorn_iterations": 20, p + "hyper_connection.epsilon": 1e-6,
            p + "leading_dense_block_count": 1, p + "swiglu_clamp_exp": [10.0] * (N + NX)}


class _T:
    def __init__(self, ne):
        self.ne = ne


class _G:
    def __init__(self):
        self.kv = _kv()
        self.tensors = {"token_embd.weight": _T([64, 96]), "output.weight": _T([64, 96])}


KDA = ["attn_norm", "ffn_norm", "attn_output", "ssm_beta", "ssm_f_a", "ssm_f_b", "ssm_g_a", "ssm_g_b", "ssm_norm"]
MLA = ["attn_norm", "ffn_norm", "attn_output", "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_q_a_norm", "attn_kv_a_norm", "attn_k_b", "attn_v_b",
       "indexer.attn_k", "indexer.attn_q_b", "indexer.proj", "indexer.k_norm", "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
       "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"]
EXACT = ["ssm_a", "ssm_dt.bias", "exp_probs_b.bias", "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight", "hc_ffn_fn.weight",
         "hc_ffn_base.weight", "hc_ffn_scale.weight", "indexer_compressor_ape.weight", "indexer_compressor_gate.weight", "indexer.k_norm.bias"]


def _canon(name):
    return GX.canon_name(load_table("glm"), name, ARCH, _kv())


def test_table_opts_in():
    assert family_for_gguf_arch(ARCH) == "glm"
    assert GX.opted_in(load_table("glm"))


def test_names_reach_the_builder_names():
    got = {}
    for k in KDA:
        got[f"blk.0.{k}.weight"] = _canon(f"blk.0.{k}.weight")
    for k in MLA:
        got[f"blk.3.{k}.weight"] = _canon(f"blk.3.{k}.weight")
    for k in EXACT:
        blk = 0 if k.startswith(("ssm_", "hc_")) else 3
        got[f"blk.{blk}.{k}"] = _canon(f"blk.{blk}.{k}")
    for k in ("token_embd.weight", "output_norm.weight", "output.weight"):
        got[k] = _canon(k)
    missing = sorted(k for k, v in got.items() if v is None)
    assert not missing, missing
    assert got["blk.3.attn_k_b.weight"] == "layers.3.attn.k_b.weight" and got["blk.3.attn_v_b.weight"] == "layers.3.attn.v_b.weight"
    assert got["blk.3.ffn_gate_exps.weight"] == "layers.3.moe.experts.gate.weight"
    assert got["blk.0.ssm_a"] == "layers.0.kda.A_log"
    assert got["token_embd.weight"] == "embed.weight" and got["output.weight"] == "head.weight"
    assert _canon(f"blk.{N}.attn_q_a.weight") is None                     # the nextn block is skipped (no draft head read from this format)


def test_kda_parts_concat_to_the_fused_names():
    A = FN.ARCHS[ARCH]
    tab = load_table("glm")
    for fused, parts in A.concat.items():
        assert GX._canon_hf(tab, f"{A.layer_prefix}0.{fused}") is not None, fused
        inv = {v: k for k, v in A.blk.items()}
        assert all(p.rpartition(".")[0] in inv for p in parts), parts


def test_only_ssm_a_is_transformed():
    import numpy as np
    from kyojin_core.weights.tensor import Tensor
    a = np.array([-1.0, -2.0, -0.5], np.float32)
    mk = lambda n: Tensor(n, n, "f32", (3,), a.nbytes, lambda: a.view(np.uint8))
    got = GX.transform(mk("blk.0.ssm_a"), ARCH, _kv())
    assert np.allclose(np.frombuffer(memoryview(got.view()).cast("B"), np.float32), np.log(-a))           # ssm_a = -exp(A_log) undone
    for n in ("blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight", "blk.0.attn_norm.weight", "output_norm.weight"):
        t = mk(n)
        assert GX.transform(t, ARCH, _kv()) is t, n


def test_config_from_metadata():
    c = FN._CONFIG["glm5next"](_G(), ARCH)
    tc = c["text_config"]
    assert tc["num_hidden_layers"] == N and tc["num_nextn_predict_layers"] == NX
    assert tc["layer_types"] == ["linear_attention", "linear_attention", "deepseek_sparse_attention", "deepseek_sparse_attention"]
    assert tc["linear_attn_config"]["kda_layers"] == [0, 1] and tc["linear_attn_config"]["full_attn_layers"] == [2, 3]
    assert tc["hc_mult"] == 4 and tc["kv_lora_rank"] == 16 and tc["swiglu_limit"] == 10.0 and tc["first_k_dense_replace"] == 1
    assert tc["tie_word_embeddings"] is False and c["vocab_size"] == 96


def test_config_refuses_rope_and_softmax_router():
    g = _G()
    g.kv[ARCH + ".rope.dimension_count"] = 64
    with pytest.raises(Exception, match="nope-only"):
        FN._CONFIG["glm5next"](g, ARCH)
    g = _G()
    g.kv[ARCH + ".expert_gating_func"] = 1
    with pytest.raises(Exception, match="sigmoid"):
        FN._CONFIG["glm5next"](g, ARCH)


def _mla_weights(split):
    from kyojin_core.add import wire
    cfg = wire.flatten_config(dict(FN._CONFIG["glm5next"](_G(), ARCH), model_type="glm5_next"))
    cfg["model_type"] = "glm5_next"
    g = builders.build(cfg, None)                                          # tensors=None: every optional weight assumed present
    names = {w for n in g.nodes for w in n.weights.values() if isinstance(w, str)}
    names |= {f"layers.{i}.attn.kv_b.weight" for i in (2, 3)}
    drop = (".attn.kv_b.weight",) if split else (".attn.k_b.weight", ".attn.v_b.weight")
    g = builders.build(cfg, {n for n in names if not n.endswith(drop)})
    return [n.weights for n in g.nodes if n.block == "attn_mla"]


def test_mla_binds_the_split_pair_when_the_pack_has_it():
    hf = _mla_weights(False)
    assert hf and all(set(w) == {"kv_b"} for w in hf)
    sp = _mla_weights(True)
    assert sp and all(set(w) == {"k_b", "v_b"} for w in sp)


@pytest.mark.skipif(not os.path.exists(REAL), reason="GLM-5.3-Flash GGUF not mounted")
def test_real_header_builds_with_every_weight():
    from kyojin_core.add import source as asrc, wire
    from kyojin_core.weights.source import open_weights
    cfg = wire.builder_config(asrc.read_config(REAL, asrc.detect_format(REAL)))
    assert cfg["model_type"] == "glm5_next" and cfg["num_hidden_layers"] == 45
    ws = open_weights(REAL, header_only=True)
    names = set(ws.names())
    g = builders.build(cfg, names)
    need = {w for n in g.nodes for w in n.weights.values() if isinstance(w, str)}
    assert not sorted(need - names)
    assert tuple(ws.get("layers.0.kda.qkv.weight").shape) == (24576, 4096)
    assert tuple(ws.get("layers.3.attn.k_b.weight").shape) == (64, 512, 256)
