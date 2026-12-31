"""qwen35 DENSE GGUF trunk (Q27 Q4_K_M class) through the vendored V1 map (weights/gguf_foreign.py, table qwen3_5 `"gguf_via": "foreign"`).

Golden = the V1 FORWARD converter (kmlx-public tests/test_gguf_arch.py _convert_qwen35: llama.cpp convert_hf_to_gguf.py for Qwen3_5TextModel + MTP,
V-tiled reorder, -exp(A_log), +1 norms, squeezed conv) applied to random HF tensors; V2 must give back the HF tensors under their canonical names
(the inverse is the vendored foreign_xform, so this checks the wiring, not a copy of itself). Then (MLX) the generic graph on the GGUF gives the
same logits / greedy tokens as on the HF safetensors pack of the same weights, and the GGUF nextn block binds the graph-MTP drafter."""
import json
import os

import numpy as np
import pytest

from kyojin_core.weights import gguf_foreign as GX
from kyojin_core.weights.names import load_table
from kyojin_core.weights.source import open_weights
from tests.weights import foreign_synth as SY

# ------------------------------------------------------------------------------- V1 forward converter + tiny qwen35 (kmlx-public tests/test_gguf_arch.py)
C = dict(H=64, V=48, I=96, nh=4, nkv=2, hd=16, nk=2, nv=6, kd=16, vd=16, K=4, L=4, rd=8, sec=[2, 1, 1, 0])
_TOP35 = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}
_BLK35 = {
    "input_layernorm.weight": "attn_norm.weight", "post_attention_layernorm.weight": "post_attention_norm.weight", "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight", "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight", "mlp.down_proj.weight": "ffn_down.weight", "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
    "linear_attn.in_proj_z.weight": "attn_gate.weight", "linear_attn.in_proj_a.weight": "ssm_alpha.weight", "linear_attn.in_proj_b.weight": "ssm_beta.weight",
    "linear_attn.out_proj.weight": "ssm_out.weight", "linear_attn.norm.weight": "ssm_norm.weight", "linear_attn.conv1d.weight": "ssm_conv1d.weight",
    "linear_attn.A_log": "ssm_a", "linear_attn.dt_proj.bias": "ssm_dt.bias", "eh_proj.weight": "nextn.eh_proj.weight", "enorm.weight": "nextn.enorm.weight",
    "hnorm.weight": "nextn.hnorm.weight", "shared_head.norm.weight": "nextn.shared_head_norm.weight"}


def _reorder(t, dim, nk, r, hd):
    shape = list(t.shape)
    new_shape = shape[:dim] + [nk, r, hd] + shape[dim + 1:]
    t = t.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return np.ascontiguousarray(t.transpose(*perm)).reshape(*shape)


def _gguf_of(name):
    if name in _TOP35:
        return _TOP35[name]
    _, _, i, rest = name.split(".", 3)
    return f"blk.{i}.{_BLK35[rest]}"


def _convert_qwen35(hf, c, n_layer):
    nk, nv, kd, vd = c["nk"], c["nv"], c["kd"], c["vd"]
    r = nv // nk
    out = {}
    for name, t in hf.items():
        t = np.asarray(t, np.float32)
        if name.startswith("mtp."):
            rem = {"mtp.fc.weight": "eh_proj.weight", "mtp.pre_fc_norm_embedding.weight": "enorm.weight", "mtp.pre_fc_norm_hidden.weight": "hnorm.weight",
                   "mtp.norm.weight": "shared_head.norm.weight"}
            name = f"model.layers.{n_layer}.{rem[name]}" if name in rem else f"model.layers.{n_layer + int(name.split('.')[2])}.{name.split('.', 3)[3]}"
        if "linear_attn." in name and nk != nv:
            if ".in_proj_qkv." in name:
                t = np.concatenate([t[:kd * nk], t[kd * nk:2 * kd * nk], _reorder(t[2 * kd * nk:], 0, nk, r, vd)], 0)
            elif ".in_proj_z." in name:
                t = _reorder(t, 0, nk, r, vd)
            elif ".in_proj_b." in name or ".in_proj_a." in name:
                t = _reorder(t, 0, nk, r, 1)
            elif ".A_log" in name or ".dt_bias" in name:
                t = _reorder(t[:, None], 0, nk, r, 1)[:, 0]
            elif ".conv1d" in name:
                d = t.squeeze()
                t = np.concatenate([d[:2 * kd * nk], _reorder(d[2 * kd * nk:], 0, nk, r, vd)], 0)
            elif ".out_proj." in name:
                t = _reorder(t, 1, nk, r, vd)
        if name.endswith(".A_log"):
            t = -np.exp(t)
        elif name.endswith(".dt_bias"):
            name = name.rpartition(".dt_bias")[0] + ".dt_proj.bias"
        elif "conv1d" in name:
            t = t.squeeze()
        elif name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight"):
            t = t + 1
        out[_gguf_of(name)] = t
    return out


def _hf_qwen35(seed=0, mtp=True):
    r = np.random.default_rng(seed)
    q = lambda *s: (r.integers(-24, 25, s) / 64).astype(np.float32)
    H, V, I = C["H"], C["V"], C["I"]
    conv = 2 * C["kd"] * C["nk"] + C["nv"] * C["vd"]
    t = {"model.embed_tokens.weight": q(V, H), "model.norm.weight": q(H), "lm_head.weight": q(V, H)}

    def mlp_attn(p, full):
        d = {p + "input_layernorm.weight": q(H), p + "post_attention_layernorm.weight": q(H), p + "mlp.gate_proj.weight": q(I, H), p + "mlp.up_proj.weight": q(I, H),
             p + "mlp.down_proj.weight": q(H, I)}
        if full:
            d.update({p + "self_attn.q_proj.weight": q(C["nh"] * C["hd"] * 2, H), p + "self_attn.k_proj.weight": q(C["nkv"] * C["hd"], H),
                      p + "self_attn.v_proj.weight": q(C["nkv"] * C["hd"], H), p + "self_attn.o_proj.weight": q(H, C["nh"] * C["hd"]),
                      p + "self_attn.q_norm.weight": q(C["hd"]), p + "self_attn.k_norm.weight": q(C["hd"])})
        return d

    for i in range(C["L"]):
        p = f"model.layers.{i}."
        full = (i + 1) % 4 == 0
        t.update(mlp_attn(p, full))
        if not full:
            a = p + "linear_attn."
            t.update({a + "in_proj_qkv.weight": q(conv, H), a + "in_proj_z.weight": q(C["nv"] * C["vd"], H), a + "in_proj_a.weight": q(C["nv"], H),
                      a + "in_proj_b.weight": q(C["nv"], H), a + "conv1d.weight": q(conv, 1, C["K"]), a + "A_log": r.integers(-8, 8, C["nv"]).astype(np.float32) / 8,
                      a + "dt_bias": q(C["nv"]), a + "norm.weight": q(C["vd"]), a + "out_proj.weight": q(H, C["nv"] * C["vd"])})
    if mtp:
        m = mlp_attn("mtp.layers.0.", True)
        m.update({"mtp.fc.weight": q(H, 2 * H), "mtp.norm.weight": q(H), "mtp.pre_fc_norm_embedding.weight": q(H), "mtp.pre_fc_norm_hidden.weight": q(H)})
        t.update(m)
    return t


def _tiny_tokenizer_kv():
    ab = [chr(c) for c in range(97, 123)]
    pairs = [ab[i] + ab[i + 1] for i in range(C["V"] - 4 - 26)]
    toks = ab + pairs + ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>"]
    return {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35", "tokenizer.ggml.tokens": toks, "tokenizer.ggml.merges": [f"{p[0]} {p[1]}" for p in pairs],
            "tokenizer.ggml.token_type": [1] * (len(toks) - 4) + [3, 3, 3, 4], "tokenizer.ggml.eos_token_id": len(toks) - 2,
            "tokenizer.ggml.padding_token_id": len(toks) - 4, "tokenizer.chat_template": "{{ messages }}"}


def _kv35(mtp=True, **over):
    kv = {"general.architecture": "qwen35", "qwen35.block_count": C["L"] + (1 if mtp else 0), "qwen35.context_length": 128, "qwen35.embedding_length": C["H"],
          "qwen35.feed_forward_length": C["I"], "qwen35.attention.head_count": C["nh"], "qwen35.attention.head_count_kv": C["nkv"],
          "qwen35.attention.key_length": C["hd"], "qwen35.attention.value_length": C["hd"], "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
          "qwen35.rope.freq_base": 1e7, "qwen35.rope.dimension_count": C["rd"], "qwen35.rope.dimension_sections": C["sec"], "qwen35.ssm.conv_kernel": C["K"],
          "qwen35.ssm.state_size": C["kd"], "qwen35.ssm.group_count": C["nk"], "qwen35.ssm.time_step_rank": C["nv"], "qwen35.ssm.inner_size": C["nv"] * C["vd"],
          "qwen35.full_attention_interval": 4, **_tiny_tokenizer_kv()}
    if mtp:
        kv["qwen35.nextn_predict_layers"] = 1
    kv.update(over)
    return kv


def _write(path, hf, mtp=True, qtype=None):
    g = _convert_qwen35(hf, dict(C), C["L"])
    tl = []
    for n, a in g.items():
        if qtype and n in qtype:
            n_, k_ = a.shape
            tl.append((n, (k_, n_), qtype[n], SY.random_blocks(qtype[n], n_, k_, np.random.default_rng(len(n)))))
        else:
            tl.append((n, tuple(reversed(a.shape)), "F32", np.ascontiguousarray(a, np.float32)))
    SY.write_gguf(str(path), _kv35(mtp), tl)
    return g


# ------------------------------------------------------------------------------------------------------------------------------- weights
def _canon(hf_name):
    tab = load_table("qwen3_5")
    return tab.map("hf", hf_name) or tab.map("hf", "model.language_model." + hf_name[len("model."):])


def _arr(t):
    dt = {"f32": np.float32, "f16": np.float16}[t.fmt]
    return np.frombuffer(memoryview(np.ascontiguousarray(t.view())).cast("B"), dtype=dt).reshape(t.shape).astype(np.float32)


def test_gguf_opens_as_the_hf_tensors_under_canonical_names(tmp_path):
    hf = _hf_qwen35()
    p = tmp_path / "m.gguf"
    _write(p, hf)
    ws = open_weights(str(p))
    assert ws.family == "qwen3_5" and not ws.unmapped()
    rng = np.random.default_rng(3)
    for n, v in hf.items():
        c = _canon(n)
        assert c is not None and c in ws, n
        t = ws.get(c)
        got = _arr(t)
        if n.endswith("conv1d.weight"):
            assert got.shape == v.shape                                       # HF [C, 1, K]
        if "in_perm" in t.meta:                                               # out_proj of the V-tiled GDN: stored columns, the activation is gathered
            assert n.endswith("linear_attn.out_proj.weight")
            x = rng.normal(size=(3, v.shape[1])).astype(np.float32)
            np.testing.assert_allclose(x[:, t.meta["in_perm"]] @ got.T, x @ v.T, rtol=1e-5, atol=1e-5)
            assert not np.array_equal(got, v)
        else:
            np.testing.assert_allclose(got, v, rtol=0, atol=2e-3 if t.fmt == "f16" else 1e-6, err_msg=n)
    n_perm = sum(1 for c in ws.names() if "in_perm" in ws.get(c).meta)
    assert n_perm == 3                                                        # the 3 GDN layers of 4


def test_untiled_file_has_no_permutation(tmp_path, monkeypatch):
    monkeypatch.setitem(C, "nv", 2)
    hf = _hf_qwen35()
    p = tmp_path / "m.gguf"
    _write(p, hf)
    ws = open_weights(str(p))
    assert not any("in_perm" in ws.get(c).meta for c in ws.names())
    c = _canon("model.layers.0.linear_attn.A_log")
    np.testing.assert_allclose(_arr(ws.get(c)), hf["model.layers.0.linear_attn.A_log"], atol=1e-6)


def test_quantised_rows_are_permuted_on_the_stored_blocks(tmp_path):
    """attn_gate stored Q8_0: the V-head row permutation moves whole stored rows (no dequant, no requant)"""
    from kyojin_core.ext.mlx import foreign_gguf as GF
    hf = _hf_qwen35()
    p = tmp_path / "m.gguf"
    _write(p, hf, qtype={"blk.0.attn_gate.weight": "Q8_0"})
    ws = open_weights(str(p))
    t = ws.get(_canon("model.layers.0.linear_attn.in_proj_z.weight"))
    assert t.fmt == "q8_0" and t.loc is None
    raw = GF.GgufFile(str(p)).raw("blk.0.attn_gate.weight")
    from kyojin_core.ext.mlx import foreign_xform as XF
    rows = XF.v_grouped_index(C["nk"], C["nv"], C["vd"])
    assert np.array_equal(np.asarray(t.view()).reshape(raw.shape[0], -1), np.asarray(raw).reshape(raw.shape[0], -1)[rows])


def test_builder_config_from_the_gguf_matches_the_hf_config(tmp_path):
    from kyojin_core.add import source, wire
    from kyojin_core.graph.builders import build
    p = tmp_path / "m.gguf"
    _write(p, _hf_qwen35())
    rc = source.read_config(str(p), "gguf")
    bc = wire.builder_config(rc)
    assert bc["model_type"] == "qwen3_5" and bc["num_hidden_layers"] == C["L"] and bc["linear_num_value_heads"] == C["nv"] and bc["mtp_num_hidden_layers"] == 1
    ws = open_weights(str(p))
    g = build(bc, set(ws.names()))
    assert set(g.weight_names()) <= set(ws.names())
    from kyojin_core.graph.builders import build_mtp
    assert set(build_mtp(bc, set(ws.names())).weight_names()) <= set(ws.names())    # the nextn block = the mtp.* head


def test_other_gguf_arches_keep_the_llama_cpp_keys(tmp_path):
    from kyojin_core.add import wire
    bc = wire.builder_config({"format": "gguf", "raw": {"general.architecture": "llama", "llama.block_count": 2}, "path": str(tmp_path / "x.gguf")})
    assert bc == {"block_count": 2, "model_type": "llama"}


# ------------------------------------------------------------------------------------------------------------------------------- MLX end to end
def _hf_pack(d, hf, cfg):
    mx = pytest.importorskip("mlx.core")
    os.makedirs(d, exist_ok=True)
    mx.save_safetensors(os.path.join(d, "model.safetensors"), {(k if not k.startswith("model.") else "model.language_model." + k[6:]): mx.array(v)
                                                               for k, v in hf.items() if not k.startswith("mtp.")})
    mx.save_safetensors(os.path.join(d, "model_mtp.safetensors"), {k: mx.array(v) for k, v in hf.items() if k.startswith("mtp.")})
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    return d


def _logits(pack, cfg, fam="qwen3_5"):
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.exec import Executor
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    W = MlxPackWeights(pack, family=fam)
    g = build(cfg, W.names())
    ex = Executor(g, MLXBackend(), W, new_state)
    ids = [3, 17, 5, 40, 22, 9, 31, 2, 11]
    out = ex.run(tokens=mx.array(ids, dtype=mx.int32), pos=mx.arange(len(ids), dtype=mx.int32), head_rows="all")["logits"]
    return np.array(out.astype(mx.float32)), W


def test_mlx_graph_on_the_gguf_equals_the_hf_pack(tmp_path):
    pytest.importorskip("mlx.core")
    from kyojin_core.add import source, wire
    hf = _hf_qwen35()
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    _write(p, hf)
    bc = wire.builder_config(source.read_config(str(p), "gguf"))
    hfc = GX.hf_config(str(p))
    hp = _hf_pack(str(tmp_path / "h"), hf, hfc)
    a, Wg = _logits(str(p), bc)
    b, _ = _logits(hp, dict(wire.flatten_config(hfc), model_type="qwen3_5"))
    assert a.shape == b.shape and np.isfinite(a).all()
    np.testing.assert_allclose(a, b, rtol=2e-3, atol=2e-3)
    assert (a.reshape(-1, a.shape[-1]).argmax(-1) == b.reshape(-1, b.shape[-1]).argmax(-1)).all()
    assert any(v.endswith("+in_perm") for v in Wg.bound.values())


def test_mlx_gguf_nextn_binds_the_graph_mtp(tmp_path):
    pytest.importorskip("mlx.core")
    from kyojin_core.add import source, wire
    from kyojin_core.spec.heads import mtp_head as GM
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    p = tmp_path / "m.gguf"
    _write(p, _hf_qwen35())
    bc = wire.builder_config(source.read_config(str(p), "gguf"))
    W = MlxPackWeights(str(p), family="qwen3_5")
    assert GM.mtp_graph(bc, W) is not None
    p2 = tmp_path / "n.gguf"
    _write(p2, _hf_qwen35(mtp=False), mtp=False)
    bc2 = wire.builder_config(source.read_config(str(p2), "gguf"))
    assert GM.mtp_graph(bc2, MlxPackWeights(str(p2), family="qwen3_5")) is None


def test_torch_load_refuses_the_column_gather_by_name(tmp_path):
    from kyojin_core.add import wire
    from kyojin_core.add.errors import AddError
    p = tmp_path / "m.gguf"
    _write(p, _hf_qwen35())
    with pytest.raises(AddError, match="input-column gather"):
        wire.refuse_in_perm(open_weights(str(p)))
    monkey = dict(C)
    q = tmp_path / "u.gguf"
    C["nv"] = 2
    try:
        _write(q, _hf_qwen35())
        wire.refuse_in_perm(open_weights(str(q)))                            # untiled file: nothing to gather, accepted
    finally:
        C.update(monkey)
