"""qwen4exp (Qwen3.8 Flash-Next) GGUF on the torch backends.

Random HF weights of a tiny Flash-Next (4 layers: 3 GDN + 1 QSA full attention, routed + shared experts, two gated hyper-connection sites per block, a PLE n-gram layer
on layer 1) -> the conversion V1 undoes (exllamav3/loader/gguf_config.name_map_qwen4exp + architecture/qwen4_exp._init_gguf, written forward here: names, +1 on
every *norm.weight but ssm_norm / the PLE norms, A_log -> -exp, conv squeezed, V heads tiled as conversion/qwen.py does for qwen35, the shared-expert gate as a vector, the
indexer's fused qk split in q_proj / k_proj, the PLE table as per_layer_token_embd + its hash arrays in the metadata) -> an F32 GGUF.
Gates: torch logits on the GGUF (weights/gguf_common.weights, the binder graph_engine uses) == torch logits on the HF pack of the same weights; V2's config of the file ==
V1 _hf_config_qwen4exp; every V1 name_map_qwen4exp tensor is served under the canonical name of its HF name."""
import importlib.util
import json
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.add import source, wire  # noqa: E402
from kyojin_core.backends import torch_weights_backend as gguf_common  # noqa: E402
from kyojin_core.weights import gguf_foreign as GX  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.weights import foreign_synth as SY  # noqa: E402
from tests.weights import test_gguf_qwen35 as Q35  # noqa: E402
from tests.weights import test_gguf_common_archs as A  # noqa: E402

V1 = os.environ.get("KYOJIN_V1_TREE", "")
C = dict(H=64, V=48, nh=4, nkv=2, hd=16, rd=8, sec=[2, 1, 1, 0], nk=2, nv=6, kd=16, vd=16, K=4, L=4, hc=4, lr=32, inh=2, ihd=16, E=8, k=2, IE=32, IS=32,
         ng=3, hpn=2, rdim=16, ple=[1], sizes=[11, 13, 17, 19])
P = "model.language_model."


def _hf(seed=0):
    r = np.random.default_rng(seed)
    q = lambda *s: (r.integers(-24, 25, s) / 64).astype(np.float32)
    H, V, hc = C["H"], C["V"], C["hc"]
    S = hc * H
    conv = 2 * C["kd"] * C["nk"] + C["nv"] * C["vd"]
    t = {P + "embed_tokens.weight": q(V, H), "lm_head.weight": q(V, H), P + "hyper_connection_mixer.hc_norm.weight": q(S),
         P + "hyper_connection_mixer.input_mix_weight_down.weight": q(C["lr"], S), P + "hyper_connection_mixer.input_mix_weight_up.weight": q(S, C["lr"])}
    for i in range(C["L"]):
        L = f"{P}layers.{i}."
        for site in ("attn_hyper_connection", "mlp_hyper_connection"):
            t.update({L + site + ".hc_norm.weight": q(S), L + site + ".input_mix_weight_down.weight": q(C["lr"], S),
                      L + site + ".input_mix_weight_up.weight": q(S, C["lr"]), L + site + ".block_inject_weight.weight": q(hc, S)})
        if (i + 1) % 4:
            a = L + "linear_attn."
            t.update({a + "in_proj_qkv.weight": q(conv, H), a + "in_proj_z.weight": q(C["nv"] * C["vd"], H), a + "in_proj_a.weight": q(C["nv"], H),
                      a + "in_proj_b.weight": q(C["nv"], H), a + "conv1d.weight": q(conv, 1, C["K"]), a + "A_log": r.integers(-8, 8, C["nv"]).astype(np.float32) / 8,
                      a + "dt_bias": q(C["nv"]), a + "norm.weight": q(C["vd"]), a + "out_proj.weight": q(H, C["nv"] * C["vd"])})
        else:
            a = L + "self_attn."
            t.update({a + "q_proj.weight": q(C["nh"] * C["hd"] * 2, H), a + "k_proj.weight": q(C["nkv"] * C["hd"], H), a + "v_proj.weight": q(C["nkv"] * C["hd"], H),
                      a + "o_proj.weight": q(H, C["nh"] * C["hd"]), a + "q_norm.weight": q(C["hd"]), a + "k_norm.weight": q(C["hd"]),
                      a + "indexer.index_qk_proj.weight": q((C["inh"] + 1) * C["ihd"], H), a + "indexer.q_layernorm.weight": q(C["ihd"]),
                      a + "indexer.k_layernorm.weight": q(C["ihd"])})
        m = L + "mlp."
        t.update({m + "gate.weight": q(C["E"], H), m + "experts.gate_proj.weight": q(C["E"], C["IE"], H), m + "experts.up_proj.weight": q(C["E"], C["IE"], H),
                  m + "experts.down_proj.weight": q(C["E"], H, C["IE"]), m + "shared_expert.gate_proj.weight": q(C["IS"], H),
                  m + "shared_expert.up_proj.weight": q(C["IS"], H), m + "shared_expert.down_proj.weight": q(H, C["IS"]), m + "shared_expert_gate.weight": q(1, H)})
        if i in C["ple"]:
            n_heads = (C["ng"] - 1) * C["hpn"]
            e = L + "ple."
            t.update({e + "key_proj.weight": q(S, n_heads * C["rdim"]), e + "value_proj.weight": q(H, n_heads * C["rdim"]), e + "conv1d.weight": q(S, 1, C["K"]),
                      e + "norm_conv.weight": q(S), e + "norm_key.weight": q(S), e + "norm_query.weight": q(S),
                      e + "ple_embedding.ngram_embedding.weight": q(sum(C["sizes"]), C["rdim"])})
    return t


def _offsets():
    return [int(v) for v in np.concatenate([[0], np.cumsum(C["sizes"])[:-1]])]


_MULT = [23703573157769, 20109073645365, 8052911324071]                        # the file's own ple.layer_multipliers (> 2**24: int64 end to end)


def _hf_arrays():
    """the hash arrays the HF pack stores as tensors (the GGUF keeps them in its metadata)"""
    out = {}
    for i in C["ple"]:
        e = f"{P}layers.{i}.ple.ple_embedding.ngram_embedding."
        out.update({e + "head_offsets": np.asarray(_offsets(), np.int64), e + "head_vocab_sizes": np.asarray(C["sizes"], np.int64),
                    e + "layer_multipliers": np.asarray(_MULT, np.int64)})
    return out


_SITE = {"attn_hyper_connection": "hc_attn", "mlp_hyper_connection": "hc_ffn"}
_HCP = {"input_mix_weight_down": "down", "input_mix_weight_up": "up", "block_inject_weight": "inject", "hc_norm": "norm"}
_GDN = {"in_proj_qkv": "attn_qkv", "in_proj_z": "attn_gate", "in_proj_b": "ssm_beta", "in_proj_a": "ssm_alpha", "out_proj": "ssm_out", "conv1d": "ssm_conv1d",
        "norm": "ssm_norm"}
_ATT = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output", "q_norm": "attn_q_norm", "k_norm": "attn_k_norm",
        "indexer.q_layernorm": "indexer.q_norm", "indexer.k_layernorm": "indexer.k_norm"}
_MLP = {"gate": "ffn_gate_inp", "shared_expert_gate": "ffn_gate_inp_shexp", "shared_expert.gate_proj": "ffn_gate_shexp", "shared_expert.up_proj": "ffn_up_shexp",
        "shared_expert.down_proj": "ffn_down_shexp", "experts.gate_proj": "ffn_gate_exps", "experts.up_proj": "ffn_up_exps", "experts.down_proj": "ffn_down_exps"}
_PLE = {"key_proj": "ple_key", "value_proj": "ple_value", "conv1d": "ple_conv1d", "norm_conv": "ple_norm_conv", "norm_key": "ple_norm_key", "norm_query": "ple_norm_query"}


def _convert(hf):
    """HF -> GGUF, the inverse of V1 name_map_qwen4exp + _init_gguf"""
    nk, nv, kd, vd = C["nk"], C["nv"], C["kd"], C["vd"]
    r = nv // nk
    tile = lambda x, dim, hd: Q35._reorder(x, dim, nk, r, hd)
    out = {}
    for name, t in hf.items():
        t = np.asarray(t, np.float32)
        top = {"lm_head.weight": "output.weight", P + "embed_tokens.weight": "token_embd.weight",
               P + "hyper_connection_mixer.input_mix_weight_down.weight": "output_hc_down.weight",
               P + "hyper_connection_mixer.input_mix_weight_up.weight": "output_hc_up.weight", P + "hyper_connection_mixer.hc_norm.weight": "output_hc_norm.weight"}
        if name in top:
            out[top[name]] = t + 1 if name.endswith("hc_norm.weight") else t
            continue
        i, rest = int(name[len(P):].split(".")[1]), name[len(P):].split(".", 2)[2]
        G = f"blk.{i}."
        mod, _, sfx = rest.rpartition(".")
        if mod.startswith(("attn_hyper_connection", "mlp_hyper_connection")):
            site, part = mod.split(".")
            out[G + f"{_SITE[site]}_{_HCP[part]}.{sfx}"] = t + 1 if part == "hc_norm" else t
        elif rest.startswith("linear_attn."):
            k = rest[len("linear_attn."):]
            if k == "A_log":
                out[G + "ssm_a"] = -np.exp(tile(t[:, None], 0, 1)[:, 0])
            elif k == "dt_bias":
                out[G + "ssm_dt.bias"] = tile(t[:, None], 0, 1)[:, 0]
            else:
                m = k.rpartition(".")[0]
                if m == "in_proj_qkv":
                    t = np.concatenate([t[:2 * kd * nk], tile(t[2 * kd * nk:], 0, vd)], 0)
                elif m == "in_proj_z":
                    t = tile(t, 0, vd)
                elif m in ("in_proj_a", "in_proj_b"):
                    t = tile(t, 0, 1)
                elif m == "conv1d":
                    d = t[:, 0, :]
                    t = np.concatenate([d[:2 * kd * nk], tile(d[2 * kd * nk:], 0, vd)], 0)
                elif m == "out_proj":
                    t = tile(t, 1, vd)
                out[G + f"{_GDN[m]}.weight"] = t
        elif rest.startswith("self_attn."):
            m = mod[len("self_attn."):]
            if m == "indexer.index_qk_proj":
                nq = C["inh"] * C["ihd"]
                out[G + "indexer.q_proj.weight"], out[G + "indexer.k_proj.weight"] = t[:nq], t[nq:]
            else:
                out[G + f"{_ATT[m]}.weight"] = t + 1 if m.endswith(("norm", "layernorm")) else t
        elif rest.startswith("mlp."):
            m = mod[len("mlp."):]
            out[G + f"{_MLP[m]}.weight"] = t.reshape(-1) if m == "shared_expert_gate" else t
        elif rest.startswith("ple."):
            m = mod[len("ple."):]
            if m == "ple_embedding.ngram_embedding":
                out["per_layer_token_embd.weight"] = t
            else:
                out[G + f"{_PLE[m]}.weight"] = t[:, 0, :] if m == "conv1d" else (t + 1 if m.startswith("norm_") else t)      # llama.cpp qwen4exp stores the PLE norms 1 + w (its graph multiplies by the stored weight)
        else:
            raise KeyError(name)
    return out


def _kv(**over):
    p = "qwen4exp."
    kv = {"general.architecture": "qwen4exp", p + "block_count": C["L"], p + "context_length": 128, p + "embedding_length": C["H"],
          p + "attention.head_count": C["nh"], p + "attention.head_count_kv": C["nkv"], p + "attention.key_length": C["hd"], p + "attention.value_length": C["hd"],
          p + "attention.layer_norm_rms_epsilon": 1e-6, p + "rope.freq_base": 1e7, p + "rope.dimension_count": C["rd"], p + "rope.dimension_sections": C["sec"],
          p + "ssm.conv_kernel": C["K"], p + "ssm.state_size": C["kd"], p + "ssm.group_count": C["nk"], p + "ssm.time_step_rank": C["nv"],
          p + "ssm.inner_size": C["nv"] * C["vd"], p + "full_attention_interval": 4, p + "expert_count": C["E"], p + "expert_used_count": C["k"],
          p + "expert_feed_forward_length": C["IE"], p + "expert_shared_feed_forward_length": C["IS"], p + "hyper_connection.count": C["hc"],
          p + "hyper_connection.low_rank": C["lr"], p + "attention.indexer.head_count": C["inh"], p + "attention.indexer.key_length": C["ihd"],
          p + "attention.indexer.top_k": 2048, p + "attention.compress_ratios": [0, 0, 0, 4], p + "embedding_length_per_layer_input": C["rdim"],
          p + "ple.conv_kernel": C["K"], p + "ple.eos_token_id": C["V"] - 2, p + "ple.head_offsets": _offsets(), p + "ple.head_vocab_sizes": C["sizes"],
          p + "ple.heads_per_ngram": C["hpn"], p + "ple.layer_multipliers": _MULT, p + "ple.layers": C["ple"], p + "ple.ngram_size": C["ng"], **Q35._tiny_tokenizer_kv()}
    kv.update(over)
    return kv


def _write(path, hf, **over):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    A._write_gguf(path, _kv(**over), _convert(hf))


def _hf_pack(d, hf, cfg):
    os.makedirs(d, exist_ok=True)
    tens = {k: ("F32", v.shape, np.ascontiguousarray(v, np.float32)) for k, v in hf.items()}
    tens.update({k: ("I64", v.shape, v) for k, v in _hf_arrays().items()})
    SY.write_safetensors(os.path.join(d, "model.safetensors"), tens)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    return d


def _hf_logits(d, cfg):
    from kyojin_core.graph.builders import build
    ws = open_weights(d, family="qwen38_flash")
    g = build(dict(wire.flatten_config(cfg), model_type=cfg["model_type"]), set(ws.names()))
    return A._run(g, gguf_common.dense_or_raw(ws, "cpu")), g


# ------------------------------------------------------------------------------------------------------------ the gates
def test_qwen4exp_gguf_on_torch_equals_the_hf_pack(tmp_path):
    hf = _hf()
    p = tmp_path / "g" / "m.gguf"
    _write(p, hf)
    a, ws = A._torch_gguf(p)
    cfg = {"model_type": "qwen4_exp", **GX.hf_config(str(p))}
    b, g = _hf_logits(_hf_pack(str(tmp_path / "h"), hf, cfg), cfg)
    assert {"ple_ngram", "qsa_indexer", "hc_gated_mix", "moe_experts", "gdn", "sigmoid_gate"} <= {n.block for n in g.nodes}     # every Flash-Next block is in the run
    A._close(a, b)


def test_qwen4exp_gguf_without_the_norm_shift_differs(tmp_path):
    """the +1 the file stores on the hyper-connection norms is undone (a file written without it does not give the HF logits)"""
    hf = _hf()
    p = tmp_path / "g" / "m.gguf"
    g = _convert(hf)
    for n in list(g):
        if "hc_" in n and n.endswith("norm.weight"):
            g[n] = g[n] - 1
    os.makedirs(p.parent)
    A._write_gguf(p, _kv(), g)
    a, _ = A._torch_gguf(p)
    cfg = {"model_type": "qwen4_exp", **GX.hf_config(str(p))}
    b, _ = _hf_logits(_hf_pack(str(tmp_path / "h"), hf, cfg), cfg)
    assert np.abs(a - b).max() > 1e-3


def test_qwen4exp_conv_weights_keep_their_f32_values(tmp_path):
    """V1 binds the stored f32 GDN / PLE conv as is ([C, K] -> [C, 1, K]); the qwen35 path casts its conv to fp16 (MLX pack parity): not for this file"""
    hf = _hf()
    r = np.random.default_rng(7)
    for k in list(hf):
        if k.endswith("conv1d.weight"):
            hf[k] = r.standard_normal(hf[k].shape).astype(np.float32) * 0.1      # not fp16-representable
    p = tmp_path / "g" / "m.gguf"
    _write(p, hf)
    get = gguf_common.weights(open_weights(str(p)), "cpu", [])
    want = _hf_dense(hf)
    for c, h in (("layers.0.gdn.conv.weight", P + "layers.0.linear_attn.conv1d.weight"), ("layers.1.ple.conv1d.weight", P + "layers.1.ple.conv1d.weight")):
        w = get(c)
        assert w.dtype == torch.float32 and tuple(w.shape) == want[h].shape            # [C, 1, K], the HF layout the MLX class sanitizes from
        np.testing.assert_array_equal(w.numpy(), want[h])


def _hf_dense(hf):
    return {k: np.asarray(v, np.float32) for k, v in hf.items()}


def test_qwen4exp_derived_tensors_ple_arrays_int64_and_indexer_qk(tmp_path):
    hf = _hf()
    p = tmp_path / "g" / "m.gguf"
    _write(p, hf)
    ws = open_weights(str(p))
    get = gguf_common.weights(ws, "cpu", [])
    m = get("layers.1.engram.ngram.layer_multipliers")
    assert m.dtype == torch.int64 and m.tolist() == _MULT
    assert get("layers.1.engram.ngram.head_offsets").tolist() == _offsets()
    assert get("layers.1.engram.ngram.table").shape == (sum(C["sizes"]), C["rdim"])
    qk = get("layers.3.attn.indexer.qk.weight")                                   # q_proj + k_proj rows, in the HF fused order (top_k > T on the toy: logits cannot see it)
    np.testing.assert_array_equal(qk.float().numpy(), hf[P + "layers.3.self_attn.indexer.index_qk_proj.weight"])


def test_qwen4exp_iq4_nl_row_table_rows_equal_the_numpy_decoder():
    """the real file's PLE table is IQ4_NL [320M, 160]: gguf_common.RowTable decodes the rows it gathers (was: NotImplementedError)"""
    from kyojin_core.ext.mlx import foreign_gguf as FG
    from kyojin_core.weights.tensor import Tensor
    raw = SY.random_blocks("IQ4_NL", 40, 160, np.random.default_rng(3))
    t = Tensor("tab", "per_layer_token_embd.weight", "iq4_nl", (40, 160), raw.nbytes, lambda: raw)
    rt = gguf_common.RowTable(t)
    ids = torch.tensor([[3, 39], [0, 3]])
    got = rt.rows(ids)
    want = FG.dequant("IQ4_NL", raw, 160)
    assert tuple(got.shape) == (2, 2, 160)
    np.testing.assert_array_equal(got.reshape(4, 160).numpy(), want[[3, 39, 0, 3]])


def test_a_ple_layer_without_its_table_is_refused():
    """a pack whose PLE layer has its projections but no n-gram table (neither SSD shards nor a row table) fails at build instead of serving without the layer"""
    from kyojin_core.graph.builders.hf_hybrid import build_qwen4_exp
    from kyojin_core.graph.spec import GraphError
    names = {"layers.1.ple.key.weight"}
    with pytest.raises(GraphError, match="without its n-gram table"):
        c = {"hidden_size": C["H"], "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "full_attention_interval": 4,
             "layer_types": ["linear_attention"] * 2, "num_experts": 8, "num_experts_per_tok": 2, "vocab_size": 48, "ple_layer_ids": [2], "hc_count": 4,
             "rms_norm_eps": 1e-6, "linear_num_key_heads": 2, "linear_num_value_heads": 6, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
             "linear_conv_kernel_dim": 4, "eos_token_id": 1}
        build_qwen4_exp(c, names)


# ------------------------------------------------------------------------------------------------------------ V1 goldens (loader/gguf_config.py)
class _Coll:
    def __init__(self, path):
        from kyojin_core.weights import gguf as G
        f = G.GgufFile(str(path), header_only=True)
        self.meta = dict(f.kv)
        self.infos = {n: (None, tuple(reversed(gi.shape)), None) for n, gi in f.infos.items()}
        f.close()


@pytest.mark.skipif(not V1, reason="KYOJIN_V1_TREE not set (V1 checkout)")
def test_v2_config_of_the_qwen4exp_gguf_equals_v1(tmp_path):
    C1 = A._v1_gguf_config()
    p = tmp_path / "g" / "m.gguf"
    _write(p, _hf())
    co = _Coll(p)
    v1 = C1._hf_config_qwen4exp(co, co.meta)["text_config"]
    v2 = GX.hf_config(str(p))
    assert {k: v for k, v in v2.items() if k != "architectures"} == v1                 # V2 = V1's text_config, every key


@pytest.mark.skipif(not V1, reason="KYOJIN_V1_TREE not set (V1 checkout)")
def test_every_v1_qwen4exp_tensor_is_served_under_its_hf_canonical_name(tmp_path):
    """V1 name_map_qwen4exp: engine (HF) key -> GGUF name. V2 serves each GGUF tensor of the file under the canonical name the table gives that HF key (experts: V1 slices
    one GGUF stack per expert, V2 binds the stack; the indexer: V1 concatenates q_proj + k_proj into index_qk_proj, so does V2); nothing of the file is left unmapped."""
    from kyojin_core.weights.names import load_table
    C1 = A._v1_gguf_config()
    p = tmp_path / "g" / "m.gguf"
    _write(p, _hf())
    co = _Coll(p)
    cfg1 = C1._hf_config_qwen4exp(co, co.meta)
    nm = C1.name_map_qwen4exp(cfg1)
    from tests.weights import v1_qwen4exp as V
    checked, bad = V.names_vs_v1(nm, open_weights(str(p)), load_table("qwen38_flash"))
    assert not bad, bad[:5]
    ws = open_weights(str(p))
    qk = [n for n in ws.names() if n.endswith("attn.indexer.qk.weight")]
    assert qk == ["layers.3.attn.indexer.qk.weight"]
    assert sorted(ws.unmapped()) == ["blk.3.indexer.k_proj.weight", "blk.3.indexer.q_proj.weight", "per_layer_token_embd.weight"]   # the parts of what derived() serves
    assert checked > 60


def test_qwen4exp_ssm_norm_is_bound_as_stored_and_the_others_shifted(tmp_path):
    """V1 _init_gguf shifts every *norm.weight but ssm_norm: a shifted ssm_norm still runs (silently wrong scale), so check the bound values themselves"""
    hf = _hf()
    p = tmp_path / "g" / "m.gguf"
    _write(p, hf)
    gg = _convert(hf)
    get = gguf_common.weights(open_weights(str(p)), "cpu", [])
    np.testing.assert_array_equal(get("layers.0.gdn.norm.weight").float().numpy(), gg["blk.0.ssm_norm.weight"])          # as stored
    np.testing.assert_array_equal(get("layers.1.ple.norm_key.weight").float().numpy(), gg["blk.1.ple_norm_key.weight"] - 1)   # shifted like every other norm
    np.testing.assert_array_equal(get("layers.0.hc.attn.norm.weight").float().numpy(), gg["blk.0.hc_attn_norm.weight"] - 1)
    np.testing.assert_array_equal(get("layers.3.attn.indexer.q_norm.weight").float().numpy(), gg["blk.3.indexer.q_norm.weight"] - 1)
    np.testing.assert_array_equal(get("hc_final.norm.weight").float().numpy(), gg["output_hc_norm.weight"] - 1)


def test_qwen4exp_ple_table_rows_follow_the_loc_rule(tmp_path):
    """the PLE table is served by row id from the file region only while its bytes are the file's (no transform: loc kept); a Tensor whose bytes were
    transformed (loc None) is read through view(), never by pread of the file region"""
    from kyojin_core.ext.mlx import foreign_xform as FX
    from kyojin_core.weights.tensor import Tensor
    p = tmp_path / "g" / "m.gguf"
    _write(p, _hf())
    ws = open_weights(str(p))
    t = ws.get("layers.1.engram.ngram.table")
    src = ws.get("per_layer_token_embd.weight")
    assert t.loc == src.loc and t.loc is not None and FX.plan("per_layer_token_embd.weight", "qwen4exp", ws.kv) is None
    rt = gguf_common.RowTable(t)                                                      # the reader of a big table (the toy's is bound dense)
    ids = torch.tensor([0, 5, sum(C["sizes"]) - 1])
    np.testing.assert_array_equal(rt.rows(ids).numpy(), np.asarray(src.view()).view(np.float32).reshape(-1, C["rdim"])[ids.numpy()])
    other = np.arange(sum(C["sizes"]) * C["rdim"], dtype=np.float32).reshape(-1, C["rdim"])           # "transformed" bytes, while loc would still point at the file
    t2 = Tensor("x", "per_layer_token_embd.weight", "f32", other.shape, other.nbytes, lambda: other.view(np.uint8), loc=None)
    np.testing.assert_array_equal(gguf_common.RowTable(t2).rows(ids).numpy(), other[ids.numpy()])


def _write_q8(path, hf):
    """the file V1 _init_gguf accepts: token_embd and the hyper-connection mixers in Q8_0 (V1 asserts the type), everything else F32"""
    gg = _convert(hf)
    r = np.random.default_rng(11)
    tens = []
    for n, a in gg.items():
        if n == "token_embd.weight" or (n.endswith(("_down.weight", "_up.weight")) and ("hc_" in n)):
            tens.append((n, tuple(reversed(a.shape)), "Q8_0", SY.random_blocks("Q8_0", a.shape[0], a.shape[1], r)))
        else:
            tens.append((n, tuple(reversed(a.shape)), "F32", np.ascontiguousarray(a, np.float32)))
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    SY.write_gguf(str(path), _kv(), tens)


@pytest.mark.skipif(not V1, reason="KYOJIN_V1_TREE not set (V1 checkout)")
def test_v2_binds_what_v1_init_gguf_serves(tmp_path):
    """V1 Qwen4ExpConfig._init_gguf run verbatim (tests/weights/v1_qwen4exp.py) on the same file: every tensor V1 serves in place of the stored bytes == the tensor
    V2 binds, bitwise (V regrouped where V1 keeps the tiled order): norm - 1 (and which ones), conv, shexp gate, hc mixers, A_log, GDN a / b, and the indexer
    qk in V1's order, cat(q_proj, k_proj): a swapped order keeps the shape"""
    from kyojin_core.weights.names import load_table
    from tests.weights import v1_qwen4exp as V
    p = tmp_path / "g" / "m.gguf"
    _write_q8(p, _hf())
    cfg, ov, _ = V.v1_overrides(str(p), str(tmp_path / "v1"))
    get = gguf_common.weights(open_weights(str(p)), "cpu", [])
    res = V.compare(ov, cfg, get, load_table("qwen38_flash"))
    kinds = {k.rsplit(".", 2)[-2] if k.endswith(".weight") else k.rsplit(".", 1)[-1] for k, _, _ in res}
    assert {"index_qk_proj", "hc_norm", "q_norm", "q_layernorm", "conv1d", "shared_expert_gate", "A_log", "in_proj_a", "in_proj_b", "input_mix_weight_down",
            "embed_tokens", "norm_key"} - kinds == {"norm_key"}                                     # V1 overrides no PLE norm (read as stored)
    bad = [x for x in res if x[1] != 0 and not x[2].startswith("dtype")]
    assert not bad, bad
    emb = [x for x in res if x[2].startswith("dtype")]
    assert [x[0] for x in emb] == [P + "embed_tokens.weight"] and emb[0][1] < 2e-2


def test_qwen4exp_a_log_is_v1s_float64_log_and_qwen35_keeps_the_shared_one():
    """V1 qwen4exp (_alog_override) takes log(-ssm_a) in float64 then rounds once; the shared qwen35 transform keeps the Mac V1 float32 log (kmlx foreign_xform).
    An f32 log matches V1 on some libms only (Accelerate yes, glibc 1 ulp off): pinned here, not left to the platform."""
    from kyojin_core.ext.mlx import foreign_xform as FX
    kv = _kv()
    x = FX.plan("blk.0.ssm_a", "qwen4exp", kv)
    assert x.post == "a_log64" and x.rows is not None
    kv35 = {k.replace("qwen4exp.", "qwen35."): v for k, v in kv.items()}
    assert FX.plan("blk.0.ssm_a", "qwen35", kv35).post == "a_log"
    a = -np.exp(np.random.default_rng(5).standard_normal(4096).astype(np.float32))
    np.testing.assert_array_equal(FX.POST["a_log64"](a), np.log(-a.astype(np.float64)).astype(np.float32))
    np.testing.assert_array_equal(FX.POST["a_log"](a), np.log(-a.astype(np.float32)))


def test_a_changed_qwen35_rule_is_refused_by_name_even_under_python_O(monkeypatch):
    """the qwen4exp set leans on the qwen35 rules: if one of them changes shape under it, the file is refused by name (a raise, not an assert that -O drops)"""
    from kyojin_core.ext.mlx import foreign_xform as FX
    kv = _kv()
    monkeypatch.setattr(FX, "_qwen35", lambda name, kv, pre="qwen35.": FX.Xf(post="conv"))
    for n in ("blk.0.attn_q_norm.weight", "blk.0.ffn_gate_inp_shexp.weight"):
        with pytest.raises(FX.GF.GgufError, match="qwen35 rule changed under qwen4exp"):
            FX._qwen4exp(n, kv)


def test_derived_is_empty_for_an_arch_the_vendored_map_does_not_know():
    """an opted-in table whose file spells its arch another way ('qwen3_5') must still open: derived() adds nothing instead of a KeyError"""
    assert GX.derived(None, "qwen3_5", {"general.architecture": "qwen3_5", "qwen3_5.block_count": 2}, None) == []
