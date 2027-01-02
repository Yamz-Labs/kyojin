"""The Mistral 5 hybrid in its HF spelling (config.json with `gdp_*` / `moe_*` / `dsa_*` keys, tensors indexed by block) loads as `mistral_large5`:
the same graph as params.json, the same canonical tensor names (dense and EXL3), the MTP layer from a sidecar shard the index does not list.
The expected HF names are written out here, independently of weights/tables/mistral_large5.json. Tiny synthetic packs, CPU only."""
from __future__ import annotations

import json
import re
import struct

import numpy as np
import pytest

from kyojin_core.graph.builders import build, build_mtp
from kyojin_core.graph.builders.wide_stream_hybrid import blocks_of
from kyojin_core.weights import open_weights, params_json as MN
from tests.weights.synth import write_st

# the published config.json of a 52-block pack in this spelling (the keys the loader reads, plus their neighbours)
FLASH_PATTERN = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
TEXT = {"model_type": "nemochonk_text", "hidden_size": 5632, "num_hidden_layers": 52, "intermediate_size": 22528, "hybrid_layer_pattern": FLASH_PATTERN,
        "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0, "head_dim": 256, "num_attention_heads": 32, "num_key_value_heads": 1,
        "dsa_head_dim": 128, "dsa_n_heads": 8, "dsa_norm_eps": 1e-6, "dsa_topk": 2048, "gdp_conv_kernel_size": 4, "gdp_decay_lower_bound": -20.0,
        "gdp_n_qk_heads": 40, "gdp_n_v_heads": 40, "gdp_num_householder": 3, "gdp_qk_head_dim": 128, "gdp_v_head_dim": 64,
        "moe_expert_hidden_dim": 7168, "moe_expert_latent_dim": 1536, "moe_expert_latent_rms_norm": True, "moe_num_experts": 512,
        "moe_num_experts_per_tok": 10, "moe_num_shared_experts": 1, "moe_packed_mxfp4": True, "moe_routed_scale": 3.16,
        "moe_router_bias_space": "logit", "moe_shortcut_pos1": True, "wide_residual_max_forget": 0.1, "wide_residual_num_streams": 3,
        "rms_norm_eps": 1e-5, "max_position_embeddings": 1048576, "unemb_logits_in_fp32": True, "tie_word_embeddings": False,
        "vocab_size": 262144, "eos_token_id": 2}
FLASH = {"model_type": "nemochonk", "architectures": ["NemoChonkForConditionalGeneration"], "vocab_size": 262144, "text_config": TEXT,
         "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "out_scales": "auto", "per_expert_hidden_dim": True}}
LM = "model.language_model."


def test_config_builds_the_hybrid_graph():
    g = build(dict(FLASH))
    blocks = blocks_of(FLASH_PATTERN)
    assert len(blocks) == 52 and g.model_type == "mistral_large5"
    assert [b[0] for b in blocks].count("M") == 40 and [b[0] for b in blocks].count("*") == 12
    assert [b[2] for b in blocks].count("-") == 4 and [b[2] for b in blocks].count("E") == 36
    by = {}
    for n in g.nodes:
        by.setdefault(n.block, []).append(n)
    assert len(by["gdn"]) == 40 and len(by["moe_latent"]) == 36
    indexers = sorted(k for k in g.states if k.startswith("idx"))
    assert indexers == sorted(f"idx{i}" for i, ch in enumerate(FLASH_PATTERN) if ch == "*")        # every sparse MQA has its own indexer
    text = repr(g.nodes)
    for want in ("sigmoid_logit", "relu2_clamp@16", "'max_forget': 0.1", "'lower_bound': -20.0"):
        assert want in text, want
    # block 3 is the first sparse MQA + MoE: its routed experts read the shortcut taken BEFORE the mixer writes (shortcut_moe_pos1)
    mix = blocks[3][1]
    order = [(n.block, tuple(n.weights.values())) for n in g.nodes]
    at = lambda name: next(i for i, (_, w) in enumerate(order) if name in w)                        # noqa: E731
    assert at(f"layers.{mix}.shortcut_moe_pre_norm.weight") < at(f"layers.{mix}.attention_connection.writer.write_logit")


def test_config_json_is_the_same_params_as_the_mistral_native_spelling(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(FLASH))
    p = MN.read_params(str(tmp_path))
    assert p["model_type"] == "mistral_large5" and p["quantization_config"]["quant_method"] == "exl3" and "mtp" not in p
    native = {"dim": 5632, "head_dim": 256, "hidden_dim": 22528, "n_heads": 32, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
              "hybrid_layer_pattern": FLASH_PATTERN, "nope": "nope", "squared_relu_tanh_clamp_scale": 16.0,
              "gdp": {"n_qk_heads": 40, "n_v_heads": 40, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
                      "decay": {"activation": "softplus", "lower_bound": -20.0}, "num_householder": 3},
              "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 7168, "expert_latent_dim": 1536,
                      "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "logit"},
              "dsa": {"topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-6,
                      "sharing": ",".join("full" if c == "*" else "off" for c in FLASH_PATTERN)},
              "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}, "model_type": "mistral_large5"}
    a, b = build(native), build(p)
    assert repr(a.nodes) == repr(b.nodes) and a.states == b.states


@pytest.mark.parametrize("key,value", [("moe_shortcut_pos1", False), ("ffn_type", "swiglu"), ("moe_num_shared_experts", 2),
                                       ("moe_router_bias_space", "other")])
def test_an_undescribed_value_is_refused(key, value):
    with pytest.raises(ValueError):
        build(dict(FLASH, text_config=dict(TEXT, **{key: value})))


# ---------------------------------------------------------------- names
PATTERN = "M-M*EMEM-*"
MIXER = {"attention.decay.A_log": "mixer.A_log", "attention.decay.dt_bias": "mixer.dt_bias", "attention.w_beta": "mixer.beta_proj",
         "attention.w_decay": "mixer.decay_proj", "attention.o_norm": "mixer.o_norm", "attention.wq": "mixer.q_proj", "attention.wk": "mixer.k_proj",
         "attention.wv": "mixer.v_proj", "attention.wo": "mixer.o_proj", "attention.wo_gate": "mixer.o_gate_proj"}


def hf_name(native: str, pattern: str) -> str:
    """the HF spelling of one Mistral-native name (conv1d parts excluded: HF stores one fused conv)"""
    static = {"tok_embeddings.weight": LM + "embed_tokens.weight", "output.weight": "lm_head.weight", "norm.weight": LM + "norm.weight",
              "wide_residual_readout.read_logit": LM + "wide_residual_readout.read_logit"}
    if native in static:
        return static[native]
    block = {}
    for b, (_, i, fk, j) in enumerate(blocks_of(pattern)):
        block[i] = b
        if fk == "-":
            block[j] = b
    i, tail = re.fullmatch(r"layers\.(\d+)\.(.+)", native).groups()
    stem, dot, leaf = tail.rpartition(".")
    if tail.startswith("attention.indexer."):
        tail = "mixer.indexer_" + tail[len("attention.indexer."):]
    elif tail in MIXER:
        tail = MIXER[tail]
    elif stem in MIXER:
        tail = MIXER[stem] + dot + leaf
    elif tail.startswith("ffn.ffn."):
        tail = "ffn." + tail[len("ffn.ffn."):]
    elif tail.startswith("shared_experts."):
        tail = "ffn.shared_" + tail[len("shared_experts."):]
    elif tail.startswith(("experts.", "gate.", "router_biases", "routed_expert", "shortcut_moe")):
        tail = "ffn." + tail
    else:
        tail = tail.replace("writer.discount.", "writer.")
    return f"{LM}layers.{block[int(i)]}.{tail}"


def _linear_names():
    out = ["output"]
    for mk, i, fk, j in blocks_of(PATTERN):
        out += [f"layers.{i}.attention.{p}" for p in ("wq", "wk", "wv", "wo")] + ([f"layers.{i}.attention.wo_gate"] if mk == "M" else [])
        if fk == "-":
            out += [f"layers.{j}.ffn.ffn.w1", f"layers.{j}.ffn.ffn.w2"]
        elif fk == "E":
            out += [f"layers.{i}.{n}" for n in ("routed_expert_down_proj", "routed_expert_up_proj", "shared_experts.w1", "shared_experts.w2",
                                                 "experts.0.w1", "experts.0.w2", "experts.1.w1", "experts.1.w2")]
    return out


def _dense_names():
    out = ["tok_embeddings.weight", "norm.weight", "wide_residual_readout.read_logit"]
    for mk, i, fk, j in blocks_of(PATTERN):
        L = f"layers.{i}."
        out += [L + "attention_norm.weight"] + [L + "attention_connection." + n for n in
                                                ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")]
        if mk == "M":
            out += [L + "attention." + n for n in ("decay.A_log", "decay.dt_bias", "w_beta.weight", "w_decay.weight", "o_norm.weight")]
        else:
            out += [L + "attention.indexer." + n for n in ("q_input_norm.weight", "q_input_norm.bias", "wq_b.weight", "wk.weight",
                                                           "k_norm.weight", "k_norm.bias", "weights_proj.weight")]
        if fk is None:
            continue
        F = f"layers.{j}." if fk == "-" else L
        out += [F + "ffn_norm.weight"] + [F + "ffn_connection." + n for n in
                                          ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit")]
        if fk == "E":
            out += [L + n for n in ("gate.weight", "router_biases", "routed_expert_norm.weight", "shortcut_moe_pre_norm.weight",
                                    "shortcut_moe_reader.read_logit")]
    return out


def _bf16(shape=(4,)):
    return ("BF16", shape, bytes(2 * int(np.prod(shape))))


def _hf_config(**text):
    return {"model_type": "nemochonk", "text_config": dict(TEXT, hybrid_layer_pattern=PATTERN, **text)}


@pytest.mark.parametrize("exl3", [True, False])
def test_every_hf_tensor_gets_its_canonical_name(tmp_path, exl3):
    t = {hf_name(n, PATTERN): _bf16() for n in _dense_names()}
    for n in _linear_names():
        pre = hf_name(n + ".weight", PATTERN)[:-len(".weight")]
        if exl3:
            t[pre + ".trellis"] = ("I16", (1, 1, 32), bytes(64))
            t[pre + ".suh"] = t[pre + ".svh"] = ("F16", (16,), bytes(32))
            t[pre + ".mul1"] = ("I32", (), bytes(4))
        else:
            t[pre + ".weight"] = _bf16((16, 16))
    gdp = [i for mk, i, _, _ in blocks_of(PATTERN) if mk == "M"]
    for i in gdp:
        t[hf_name(f"layers.{i}.attention.wq.weight", PATTERN).replace("q_proj", "conv1d")] = _bf16((12, 1, 4))
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps(_hf_config()))
    ws = open_weights(str(tmp_path), family="mistral_large5")
    want = set(_dense_names()) | {n + ".weight" for n in _linear_names()}
    want |= {f"layers.{i}.gdn.{n}.weight" for i in gdp for n in ("conv", "qkv")}
    want |= {f"layers.{i}.gdn.qkv.weight" for _, i, _, _ in blocks_of(PATTERN)}          # wq|wk|wv exist on the MQA layers too: same table rule
    assert set(ws.names()) == want
    assert all(ws.get(n).fmt == ("exl3" if exl3 else "bf16") for n in (x + ".weight" for x in _linear_names()))
    q = ws.get(f"layers.{gdp[0]}.gdn.qkv.weight")
    assert q.meta["concat"] == [hf_name(f"layers.{gdp[0]}.attention.{p}.weight", PATTERN) for p in ("wq", "wk", "wv")]


# ---------------------------------------------------------------- a whole tiny pack, both spellings
def _tiny(tmp_path):
    """(native pack dir, HF pack dir): the same tensors (MXFP4 experts) and the same MTP layer, the HF one with its MTP in an unlisted sidecar"""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from tests.models import test_mistral5_serve as S

    T = S._tensors()
    for k in [k for k in T if k.startswith("layers.3.attention.indexer.")]:            # HF has no sharing list: every '*' carries an indexer
        T[k.replace("layers.3.", "layers.9.")] = T[k].clone()
    params = dict(S.PARAMS, dsa=dict(S.PARAMS["dsa"], sharing=None), moe=dict(S.PARAMS["moe"], router_bias_space="logit"))
    native, hf = tmp_path / "native", tmp_path / "hf"
    native.mkdir(), hf.mkdir()
    save_file(dict(T), str(native / "consolidated.safetensors"))
    (native / "params.json").write_text(json.dumps(params))

    H, conv = {}, {}
    for k, v in T.items():
        if k.startswith("mtp"):
            continue
        m = re.fullmatch(r"(layers\.\d+)\.attention\.([qkv])_conv1d\.weight", k)
        if m:
            conv.setdefault(m.group(1), {})[m.group(2)] = v
            continue
        H[hf_name(k, S.PATTERN)] = v
    for L, p in conv.items():
        H[hf_name(L + ".attention.wq.weight", S.PATTERN).replace("q_proj", "conv1d")] = torch.cat([p["q"], p["k"], p["v"]]).unsqueeze(1).contiguous()
    save_file(H, str(hf / "model.safetensors"))
    (hf / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in H}}))
    save_file({k: v for k, v in T.items() if k.startswith("mtp")}, str(hf / "model-mtp.safetensors"))

    g, m, d, P = params["gdp"], params["moe"], params["dsa"], params
    text = {"model_type": "nemochonk_text", "hidden_size": P["dim"], "hybrid_layer_pattern": S.PATTERN, "head_dim": P["head_dim"],
            "intermediate_size": P["hidden_dim"], "num_attention_heads": P["n_heads"], "num_key_value_heads": P["n_kv_heads"],
            "rms_norm_eps": P["norm_eps"], "vocab_size": P["vocab_size"], "max_position_embeddings": 4096, "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": P["squared_relu_tanh_clamp_scale"], "gdp_n_qk_heads": g["n_qk_heads"], "gdp_n_v_heads": g["n_v_heads"],
            "gdp_qk_head_dim": g["qk_head_dim"], "gdp_v_head_dim": g["v_head_dim"], "gdp_conv_kernel_size": g["conv_kernel_size"],
            "gdp_num_householder": g["num_householder"], "moe_num_experts": m["num_experts"], "moe_num_experts_per_tok": m["num_experts_per_tok"],
            "moe_routed_scale": m["routed_scale"], "moe_router_bias_space": "logit", "moe_expert_hidden_dim": m["expert_hidden_dim"],
            "moe_expert_latent_dim": m["expert_latent_dim"], "dsa_topk": d["topk"], "dsa_n_heads": d["n_heads"], "dsa_head_dim": d["head_dim"],
            "dsa_norm_eps": d["norm_eps"], "wide_residual_num_streams": 3, "wide_residual_max_forget": 0.1, "eos_token_id": 2}
    (hf / "config.json").write_text(json.dumps({"model_type": "nemochonk", "text_config": text}))
    for p in (native, hf):
        (p / "tekken.json").write_text(json.dumps(S._tekken()))
    return str(native), str(hf)


def test_sidecar_mtp_shard_is_found_and_built(tmp_path):
    _, hf = _tiny(tmp_path)
    p = MN.read_params(hf)
    assert p["num_nextn_predict_layers"] == 1
    assert p["mtp"]["is_moe"] and p["mtp"]["shortcut_moe"] and p["mtp"]["dsa"] == p["dsa"] and p["mtp"]["depth"] == 3
    ws = open_weights(hf, family="mistral_large5")
    assert "mtp_linear.weight" in ws and "mtp_layers.0.experts.0.w1.weight_scale" in ws
    g = build_mtp(p, ws.names())
    assert g.model_type == "mistral_large5_mtp" and g.config["mtp_input"]["tap"] == "hidden"
    # the raw config.json declares nothing: the tensors decide
    raw = json.load(open(f"{hf}/config.json"))
    assert repr(build_mtp(raw, ws.names()).nodes) == repr(g.nodes)


MTP_HF = {"mtp_linear.weight": "mtp.fc.weight", "mtp_norm_e.weight": "mtp.pre_fc_norm_embedding.weight", "mtp_norm_h.weight": "mtp.pre_fc_norm_hidden.weight",
          "mtp_norm.weight": "mtp.norm.weight"}


def mtp_hf_name(native: str) -> str:
    """the HF spelling of one tensor of the Mistral-native MTP layer"""
    if native in MTP_HF:
        return MTP_HF[native]
    tail = native[len("mtp_layers.0."):]
    if tail.startswith("attention.indexer."):
        tail = "mixer.indexer_" + tail[len("attention.indexer."):]
    elif tail.startswith("attention.w"):
        tail = "mixer." + tail[len("attention.w")] + "_proj.weight"
    elif tail.startswith("shared_experts."):
        tail = "ffn.shared_" + tail[len("shared_experts."):]
    elif tail not in ("attention_norm.weight", "ffn_norm.weight"):
        tail = "ffn." + tail
    return "mtp.layers.0." + tail


def test_mtp_layer_in_the_hf_spelling_drafts_the_same(tmp_path):
    """a pack that stores the layer as `mtp.layers.0.*` (an EXL3 conversion) binds it like the Mistral-native names: same layer graph, same drafts"""
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.spec.heads.mtp_gqa import auto_drafter
    native, hf = _tiny(tmp_path)
    want = MN.read_params(hf)["mtp"]
    side = f"{hf}/model-mtp.safetensors"
    T = load_file(side)
    save_file({mtp_hf_name(k): v.clone() for k, v in T.items()}, side)
    assert set(T) <= set(open_weights(hf, family="mistral_large5").names())
    assert MN.read_params(hf)["mtp"] == want
    ids = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33])
    h = torch.randn(len(ids), 64, generator=torch.Generator().manual_seed(2))
    drafts = []
    for pk in (load_pack(native, "cpu"), load_pack(hf, "cpu")):
        d = auto_drafter(Executor(pk.graph, pk.backend, pk.weights, new_state=pk.new_state), depth=3)
        assert d is not None and d.name == "mtp"
        drafts.append(d.head.rows(d.ex, ids, h, 0))
    assert torch.equal(drafts[0], drafts[1])


def test_without_the_sidecar_there_is_no_mtp(tmp_path):
    import os
    _, hf = _tiny(tmp_path)
    os.remove(f"{hf}/model-mtp.safetensors")
    assert "mtp" not in MN.read_params(hf)


def test_load_pack_hf_equals_the_mistral_native_pack(tmp_path):
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.spec.heads.mtp_gqa import auto_drafter

    native, hf = _tiny(tmp_path)
    a, b = load_pack(native, "cpu"), load_pack(hf, "cpu")
    assert b.model_type == "mistral_large5" and b.family == "mistral5" and b.eos == {2}
    ids = torch.tensor([3, 17, 42, 8, 8, 1, 29, 33, 5, 11, 47, 0])
    out = []
    for pk in (a, b):
        ex = Executor(pk.graph, pk.backend, pk.weights, new_state=pk.new_state)
        out.append(ex.run(tokens=ids, pos=torch.arange(len(ids))))
    assert torch.equal(out[0]["logits"], out[1]["logits"])
    h = torch.randn(len(ids), 64, generator=torch.Generator().manual_seed(2))
    drafts = []
    for pk in (a, b):                                                   # the MTP layer, its MXFP4 experts included (HF side: from the sidecar)
        d = auto_drafter(Executor(pk.graph, pk.backend, pk.weights, new_state=pk.new_state), depth=3)
        assert d is not None and d.name == "mtp" and d.depth == 3
        drafts.append(d.head.rows(d.ex, ids, h, 0))
    assert torch.equal(drafts[0], drafts[1])


def test_chat_family():
    from kyojin_core.chat import registry
    for mt in ("nemochonk", "nemochonk_text", "mistral_large5"):
        assert registry.family_of(mt, fallback=None) == "mistral5"


def test_mlx_binds_an_hf_keyed_exl3_pack(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_exl3 import Exl3MlxConcat, Exl3MlxExperts, Exl3MlxLinear
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    from tests.mlx import test_mistral5_exl3_load as M

    mx.set_default_device(mx.cpu)
    M._pack(tmp_path)
    raw = (tmp_path / "model.safetensors").read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    t, conv = {}, {}
    for k, d in json.loads(raw[8:8 + n]).items():
        data = raw[8 + n + d["data_offsets"][0]:8 + n + d["data_offsets"][1]]
        m = re.fullmatch(r"layers\.0\.attention\.([qkv])_conv1d\.weight", k)
        if m:
            conv[m.group(1)] = data
            continue
        # that pack's MoE (under 1) and dense FFN (under 2), placed where pattern "M-*E" has them
        k = k.replace("layers.1.", "layers.2.") if k.startswith("layers.1.") else k.replace("layers.2.ffn.ffn.", "layers.1.ffn.ffn.")
        pre, leaf = k.rsplit(".", 1)
        if leaf in ("trellis", "suh", "svh", "mul1"):
            new = hf_name(pre + ".weight", "M-*E")[:-len(".weight")] + "." + leaf
        else:
            new = hf_name(k, "M-*E")
        t[new] = (d["dtype"], tuple(d["shape"]), data)
    t[LM + "layers.0.mixer.conv1d.weight"] = ("BF16", (3 * 4 * 8, 1, 4), b"".join(conv[p] for p in "qkv"))
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "nemochonk", "text_config": dict(TEXT, hybrid_layer_pattern="M-*E")}))
    W = MlxPackWeights(str(tmp_path), family="mistral_large5", exl3_factory=M._factory)
    q = W("layers.0.gdn.qkv.weight")
    assert isinstance(q, Exl3MlxConcat) and (q.nout, q.kin) == (M.NQ + 2 * M.NKV, M.H)
    for name in ("layers.1.ffn.ffn.w1.weight", "layers.2.shared_experts.w2.weight", "output.weight"):
        assert isinstance(W(name), Exl3MlxLinear), name
    assert W("layers.0.gdn.conv.weight").shape[0] == 3 * 4 * 8
    up = W("layers.2.experts.up.weight")
    assert isinstance(up, Exl3MlxExperts) and up.n_expert == M.E
