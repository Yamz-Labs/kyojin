"""qwen3_5_moe (Qwen3.5 / 3.6 35B-A3B) builder golden: the V2 graph (hf_hybrid.build_qwen3_5_moe, real MLXBackend on mx.cpu) == the mlx-lm qwen3_5_moe class
(the class V1 served this model with) on a tiny random model: full-sequence logits, and prefill + decode through the recurrent / KV states. Also checks the
qwen3_5_moe weight table (HF and llama.cpp qwen35moe names) and that the dense qwen3_5 graph is unchanged by the shared trunk."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mlm = pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.weights.names import family_for_gguf_arch, load_table  # noqa: E402

@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    """The default residual stream is fp16 (V1 numerics); these goldens compare to the fp32 mlx-lm reference at 1e-5, so pin the fp32 arm."""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")

TC = dict(model_type="qwen3_5_moe_text", hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
          vocab_size=97, max_position_embeddings=4096, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
          linear_conv_kernel_dim=4, tie_word_embeddings=False, full_attention_interval=4, num_experts=8, num_experts_per_tok=3, shared_expert_intermediate_size=48,
          moe_intermediate_size=32, norm_topk_prob=True, intermediate_size=48, attn_output_gate=True,
          rope_parameters={"type": "default", "mrope_section": [2, 1, 1], "rope_theta": 10000.0, "partial_rotary_factor": 0.5})
NORMS = (".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight", ".q_norm.weight", ".k_norm.weight")


@pytest.fixture(scope="module")
def models():
    mx.set_default_device(mx.cpu)
    mx.random.seed(3)
    m = mlm.Model(mlm.ModelArgs.from_dict({"model_type": "qwen3_5_moe", "text_config": dict(TC)}))
    rs = np.random.RandomState(5)
    flat = {}
    for k, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(m.parameters()):
        a = rs.normal(0, 0.08, v.shape).astype(np.float32)
        if k.endswith(NORMS):
            a = 1.0 + 0.1 * a                                       # mlx-lm holds the norms with the +1 folded in
        if k.endswith("A_log"):
            a = np.log(rs.uniform(1, 8, v.shape)).astype(np.float32)
        if k.endswith("dt_bias"):
            a = rs.uniform(-1, 1, v.shape).astype(np.float32)
        if k.endswith("embed_tokens.weight"):
            a = rs.normal(0, 1.0, v.shape).astype(np.float32)
        flat[k] = mx.array(a)
    m.load_weights(list(flat.items()))
    # the same weights in HF checkpoint form (what a safetensors pack / the GGUF config + transforms hand to V2): norms stored w - 1, conv [C, 1, K]
    hf = {}
    for k, v in flat.items():
        a = np.asarray(v)
        k = k.replace("language_model.model.", "model.language_model.").replace("language_model.lm_head", "lm_head")
        if k.endswith(NORMS):
            a = a - 1.0
        if "conv1d.weight" in k:
            a = np.moveaxis(a, 2, 1)
        hf[k] = a
    tab = load_table("qwen3_5_moe")
    W = {}
    for k, a in hf.items():
        c = tab.map("hf", k)
        assert c, k
        W[c] = mx.array(a)
    return m, W


def _v2(W, toks, chunks):
    g = build(dict(TC, model_type="qwen3_5_moe"), set(W))
    be = MLXBackend()
    ex = Executor(g, be, lambda n: W.get(n), new_state)
    outs, p = [], 0
    for n in chunks:
        t = toks[p:p + n]
        o = ex.run(tokens=mx.array(np.array(t, np.int32)), pos=mx.array(np.arange(p, p + n, dtype=np.int32)), head_rows="all")["logits"]
        outs.append(np.asarray(o.astype(mx.float32)).reshape(n, -1))
        p += n
    return np.concatenate(outs)


def _ref(m, toks, chunks):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(m)
    outs, p = [], 0
    for n in chunks:
        o = m(mx.array([toks[p:p + n]]), cache=cache)
        outs.append(np.asarray(o[0].astype(mx.float32)))
        p += n
    return np.concatenate(outs)


TOKS = [int(x) for x in np.random.RandomState(11).randint(0, 97, 13)]


@pytest.mark.parametrize("chunks", [(13,), (9, 1, 1, 1, 1)], ids=["prefill", "prefill+decode"])
def test_qwen3_5_moe_graph_equals_mlx_lm_class(models, chunks):
    m, W = models
    ref = _ref(m, TOKS, chunks)
    got = _v2(W, TOKS, chunks)
    assert got.shape == ref.shape
    err = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    assert err < 2e-4, err
    assert (got.argmax(-1) == ref.argmax(-1)).all()


def test_qwen3_5_moe_graph_structure():
    g = build(dict(TC, model_type="qwen3_5_moe"))
    blocks = [n.block for n in g.nodes]
    assert blocks.count("moe_route") == 4 and blocks.count("moe_experts") == 4 and blocks.count("gdn") == 3 and blocks.count("sigmoid_gate") >= 4
    rt = next(n for n in g.nodes if n.block == "moe_route")
    assert (rt.params["score"], rt.params["norm"], rt.params["top_k"]) == ("softmax", True, 3)
    assert not any(n.block == "dense_mlp" and ".shared" not in n.id for n in g.nodes)
    no_shared = build(dict(TC, model_type="qwen3_5_moe"), {"head.weight"} | {f"layers.{i}.moe.router.weight" for i in range(4)})   # untied: a pack has a head
    assert not any(".shared" in n.id for n in no_shared.nodes)                  # a file without shared experts builds without them


def test_dense_qwen3_5_graph_unchanged_by_the_shared_trunk():
    c = dict(TC, model_type="qwen3_5")
    for k in ("num_experts", "num_experts_per_tok", "shared_expert_intermediate_size", "moe_intermediate_size"):
        c.pop(k)
    g = build(c)
    assert g.model_type == "qwen3_5"
    assert not any(n.block in ("moe_route", "moe_experts") for n in g.nodes)
    assert sum(n.block == "dense_mlp" for n in g.nodes) == 4


def test_qwen35moe_gguf_names_map_to_the_graph():
    assert family_for_gguf_arch("qwen35moe") == "qwen3_5_moe"
    tab = load_table("qwen3_5_moe")
    want = {"blk.3.ffn_gate_inp.weight": "layers.3.moe.router.weight", "blk.3.ffn_gate_exps.weight": "layers.3.moe.experts.gate.weight",
            "blk.3.ffn_down_exps.weight": "layers.3.moe.experts.down.weight", "blk.0.ffn_up_shexp.weight": "layers.0.moe.shared.up.weight",
            "blk.0.ffn_gate_inp_shexp.weight": "layers.0.moe.shared.gate_scalar.weight", "blk.0.attn_qkv.weight": "layers.0.gdn.qkv.weight",
            "blk.0.ssm_a": "layers.0.gdn.A_log", "blk.0.ssm_dt.bias": "layers.0.gdn.dt_bias", "blk.3.attn_q.weight": "layers.3.attn.q.weight",
            "token_embd.weight": "embed.weight", "output.weight": "head.weight", "output_norm.weight": "final_norm.weight"}
    for k, v in want.items():
        assert tab.map("gguf", k) == v, k
    need = build(dict(TC, model_type="qwen3_5_moe")).weight_names(optional=False)
    mapped = {tab.map("gguf", f"blk.{L}.{s}") for L in range(4) for s in ("attn_norm.weight", "post_attention_norm.weight", "attn_q.weight", "attn_k.weight",
              "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_qkv.weight", "attn_gate.weight", "ssm_alpha.weight",
              "ssm_beta.weight", "ssm_out.weight", "ssm_norm.weight", "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ffn_gate_inp.weight", "ffn_gate_exps.weight",
              "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_inp_shexp.weight")}
    mapped |= {tab.map("gguf", k) for k in ("token_embd.weight", "output.weight", "output_norm.weight")}
    assert set(need) - mapped == set()
