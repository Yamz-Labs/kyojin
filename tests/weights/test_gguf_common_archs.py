"""V1 GGUF capability on the torch backends (TorchRef family = CPU oracle of CUDA / ROCm): the V1 archs llama, qwen3, qwen35, qwen35moe.

Per arch: random HF weights -> the llama.cpp FORWARD converter (V1 kmlx-public tests/test_gguf_arch.py: names, LlamaModel.permute of q / k, the qwen35
V-tiled GDN reorder, -exp(A_log), +1 norms, squeezed conv; tests/weights/test_gguf_qwen35.py holds the qwen35 one) -> an F32 GGUF. Gate: the torch graph on
the GGUF (weights through gguf_common.weights, the binder graph_engine uses for GGUF on cuda / rocm / torch_ref) gives the logits of the torch graph
on the HF safetensors pack of the same weights. Config gate: V2's HF config of a qwen35 / qwen35moe GGUF == V1 loader/gguf_config._hf_config_qwen35moe
(KYOJIN_V1_TREE). qwen4exp: no V2 name / config map yet (ext/mlx/foreign_names, tables/qwen38_flash.json): pinned as refused by name."""
import importlib.util
import json
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.add import source, wire  # noqa: E402
from kyojin_core.backends import torch_ref as T  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.backends import torch_weights_backend as gguf_common  # noqa: E402
from kyojin_core.weights import gguf_foreign as GX  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.weights import foreign_synth as SY  # noqa: E402
from tests.weights import test_gguf_qwen35 as Q35  # noqa: E402

IDS = [3, 17, 5, 40, 22, 9, 31, 2, 11]
V1 = os.environ.get("KYOJIN_V1_TREE", "")
D = dict(H=64, V=48, I=96, nh=4, nkv=2, hd=16, L=2)                       # dense archs (V1 test_gguf_arch _tiny_dense sizes)


# ------------------------------------------------------------------------------------------------------------ run one graph on torch (CPU)
def _run(g, W):
    ex = Executor(g, T.TorchRef(), W, T.new_state)
    return ex.run(tokens=torch.tensor(IDS), pos=torch.arange(len(IDS)), head_rows="all")["logits"].float().numpy()


def _torch_gguf(path):
    """the GGUF as graph_engine loads it for a torch backend: builder_config of the file, graph on the stored names, gguf_common.weights"""
    ws = open_weights(str(path))
    bc = wire.builder_config(source.read_config(str(path), "gguf"))
    names = set(ws.names()) | {t for t in (getattr(ws.get(n), "native", None) for n in list(ws.names())) if t}
    g = build(bc, names)
    experts = [w for n in g.nodes if n.block == "moe_experts" for w in n.weights.values()]
    return _run(g, gguf_common.weights(ws, "cpu", experts)), ws


def _torch_hf(d, cfg, family):
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    ws = open_weights(d, family=family)
    g = build(dict(wire.flatten_config(cfg), model_type=cfg["model_type"]), set(ws.names()))
    return _run(g, wire.torch_weights(ws, "cpu"))


def _write_hf(d, tensors):
    os.makedirs(d, exist_ok=True)
    SY.write_safetensors(os.path.join(d, "model.safetensors"), {k: ("F32", v.shape, np.ascontiguousarray(v, np.float32)) for k, v in tensors.items()})
    return d


def _write_gguf(path, kv, gg):
    SY.write_gguf(str(path), kv, [(n, tuple(reversed(a.shape)), "F32", np.ascontiguousarray(a, np.float32)) for n, a in gg.items()])


def _close(a, b, tol=1e-4):
    assert a.shape == b.shape and np.isfinite(a).all()
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol * max(1.0, float(np.abs(b).max())))
    assert (a.argmax(-1) == b.argmax(-1)).all()


# ------------------------------------------------------------------------------------------------------------ llama / qwen3 (dense GQA)
def _q(r, *s):
    return (r.integers(-24, 25, s) / 64).astype(np.float32)


def _hf_dense(qk_norm, seed=0):
    r = np.random.default_rng(seed)
    H, V, I, nh, nkv, hd = D["H"], D["V"], D["I"], D["nh"], D["nkv"], D["hd"]
    t = {"model.embed_tokens.weight": _q(r, V, H), "model.norm.weight": 1 + _q(r, H), "lm_head.weight": _q(r, V, H)}
    for i in range(D["L"]):
        p = f"model.layers.{i}."
        t.update({p + "input_layernorm.weight": 1 + _q(r, H), p + "post_attention_layernorm.weight": 1 + _q(r, H),
                  p + "self_attn.q_proj.weight": _q(r, nh * hd, H), p + "self_attn.k_proj.weight": _q(r, nkv * hd, H),
                  p + "self_attn.v_proj.weight": _q(r, nkv * hd, H), p + "self_attn.o_proj.weight": _q(r, H, nh * hd),
                  p + "mlp.gate_proj.weight": _q(r, I, H), p + "mlp.up_proj.weight": _q(r, I, H), p + "mlp.down_proj.weight": _q(r, H, I)})
        if qk_norm:
            t.update({p + "self_attn.q_norm.weight": 1 + _q(r, hd), p + "self_attn.k_norm.weight": 1 + _q(r, hd)})
    return t


_DENSE_NAMES = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
                "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
                "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
_TOP = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", "lm_head.weight": "output.weight"}


def _permute(w, n_head, n_head_kv):
    """llama.cpp conversion/llama.py LlamaModel.permute (V1 kmlx-public tests/test_gguf_arch.py _permute)"""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _convert_dense(hf, arch):
    out = {}
    for k, w in hf.items():
        if k in _TOP:
            out[_TOP[k]] = w
            continue
        _, _, i, rest = k.split(".", 3)
        mod = rest.rsplit(".", 1)[0]
        if arch == "llama" and mod == "self_attn.q_proj":
            w = _permute(w, D["nh"], D["nh"])
        elif arch == "llama" and mod == "self_attn.k_proj":
            w = _permute(w, D["nh"], D["nkv"])
        out[f"blk.{i}.{_DENSE_NAMES[mod]}.weight"] = w
    return out


def _kv_dense(arch):
    p = arch + "."
    kv = {"general.architecture": arch, p + "block_count": D["L"], p + "context_length": 128, p + "embedding_length": D["H"], p + "feed_forward_length": D["I"],
          p + "attention.head_count": D["nh"], p + "attention.head_count_kv": D["nkv"], p + "attention.layer_norm_rms_epsilon": 1e-6, p + "rope.freq_base": 10000.0,
          p + "attention.key_length": D["hd"], p + "attention.value_length": D["hd"], p + "rope.dimension_count": D["hd"], **Q35._tiny_tokenizer_kv()}
    return kv


def _cfg_dense(model_type):
    return {"model_type": model_type, "architectures": ["LlamaForCausalLM" if model_type == "llama" else "Qwen3ForCausalLM"], "hidden_size": D["H"],
            "num_hidden_layers": D["L"], "intermediate_size": D["I"], "num_attention_heads": D["nh"], "num_key_value_heads": D["nkv"], "head_dim": D["hd"],
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "vocab_size": D["V"], "max_position_embeddings": 128, "tie_word_embeddings": False, "hidden_act": "silu"}


@pytest.mark.parametrize("arch", ["llama", "qwen3"])
def test_dense_gguf_on_torch_equals_the_hf_pack(tmp_path, arch):
    hf = _hf_dense(qk_norm=arch == "qwen3")
    p = tmp_path / f"{arch}.gguf"
    _write_gguf(p, _kv_dense(arch), _convert_dense(hf, arch))
    a, _ = _torch_gguf(p)
    b = _torch_hf(_write_hf(str(tmp_path / "hf"), hf), _cfg_dense(arch), "llama")
    _close(a, b)


def test_llama_gguf_without_the_q_k_permute_differs(tmp_path):
    """the converter permute is undone somewhere on the GGUF path: the same file written WITHOUT it does not give the HF logits (V1 test of the same name)"""
    hf = _hf_dense(qk_norm=False)
    p = tmp_path / "llama.gguf"
    _write_gguf(p, _kv_dense("llama"), _convert_dense(hf, "qwen3"))             # names only: no permute
    a, _ = _torch_gguf(p)
    b = _torch_hf(_write_hf(str(tmp_path / "hf"), hf), _cfg_dense("llama"), "llama")
    assert np.abs(a - b).max() > 1e-2


# ------------------------------------------------------------------------------------------------------------ qwen35 (dense GDN hybrid)
def _hf_pack35(d, hf, cfg):
    _write_hf(d, {(k if not k.startswith("model.") else "model.language_model." + k[6:]): v for k, v in hf.items() if not k.startswith("mtp.")})
    return d


def test_qwen35_gguf_on_torch_equals_the_hf_pack(tmp_path):
    hf = Q35._hf_qwen35(mtp=False)
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    Q35._write(p, hf, mtp=False)
    a, ws = _torch_gguf(p)
    assert any("in_perm" in getattr(ws.get(n), "meta", {}) for n in ws.names())         # the V-tiled out_proj column order is on this path
    hfc = GX.hf_config(str(p))
    b = _torch_hf(_hf_pack35(str(tmp_path / "h"), hf, hfc), hfc, "qwen3_5")
    _close(a, b)


# ------------------------------------------------------------------------------------------------------------ qwen35moe (GDN hybrid + routed / shared experts)
E, K, IE, IS = 8, 2, 32, 48


def _hf_qwen35moe(seed=0):
    r = np.random.default_rng(seed)
    H = Q35.C["H"]
    t = {k: v for k, v in Q35._hf_qwen35(seed, mtp=False).items() if ".mlp." not in k}
    for i in range(Q35.C["L"]):
        p = f"model.layers.{i}.mlp."
        t.update({p + "gate.weight": _q(r, E, H), p + "experts.gate_proj.weight": _q(r, E, IE, H), p + "experts.up_proj.weight": _q(r, E, IE, H),
                  p + "experts.down_proj.weight": _q(r, E, H, IE), p + "shared_expert.gate_proj.weight": _q(r, IS, H),
                  p + "shared_expert.up_proj.weight": _q(r, IS, H), p + "shared_expert.down_proj.weight": _q(r, H, IS), p + "shared_expert_gate.weight": _q(r, 1, H)})
    return t


_MOE_G = {"mlp.gate.weight": "ffn_gate_inp.weight", "mlp.experts.gate_proj.weight": "ffn_gate_exps.weight", "mlp.experts.up_proj.weight": "ffn_up_exps.weight",
          "mlp.experts.down_proj.weight": "ffn_down_exps.weight", "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
          "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight", "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
          "mlp.shared_expert_gate.weight": "ffn_gate_inp_shexp.weight"}


def _kv35moe():
    kv = {k.replace("qwen35.", "qwen35moe."): v for k, v in Q35._kv35(mtp=False).items() if k != "qwen35.feed_forward_length"}
    kv.update({"general.architecture": "qwen35moe", "qwen35moe.expert_count": E, "qwen35moe.expert_used_count": K,
               "qwen35moe.expert_feed_forward_length": IE, "qwen35moe.expert_shared_feed_forward_length": IS})
    return kv


def _write35moe(path, hf):
    gg = Q35._convert_qwen35({k: v for k, v in hf.items() if ".mlp." not in k}, dict(Q35.C), Q35.C["L"])     # trunk: the V1 qwen35 converter
    for k, v in hf.items():
        if ".mlp." in k:
            _, _, i, rest = k.split(".", 3)
            gg[f"blk.{i}.{_MOE_G[rest]}"] = v
    _write_gguf(path, _kv35moe(), gg)


def test_qwen35moe_gguf_on_torch_equals_the_hf_pack(tmp_path):
    hf = _hf_qwen35moe()
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    _write35moe(p, hf)
    a, _ = _torch_gguf(p)
    hfc = GX.hf_config(str(p))
    b = _torch_hf(_hf_pack35(str(tmp_path / "h"), hf, hfc), hfc, "qwen3_5_moe")
    _close(a, b)


# ------------------------------------------------------------------------------------------------------------ V1 config golden (loader/gguf_config.py)
def _v1_gguf_config():
    """V1 exllamav3/loader/gguf_config.py loaded by path: its two sibling imports stubbed (only the _hf_config_* functions are used)."""
    stubs = {"exllamav3": types.ModuleType("exllamav3"), "exllamav3.loader": types.ModuleType("exllamav3.loader"),
             "exllamav3.loader.gguf_collection": types.ModuleType("exllamav3.loader.gguf_collection"),
             "exllamav3.loader.gguf_registry": types.ModuleType("exllamav3.loader.gguf_registry")}
    stubs["exllamav3.loader.gguf_collection"].GGUFCollection = object
    reg = stubs["exllamav3.loader.gguf_registry"]
    reg.Block, reg.register, reg.class_block = (lambda *a, **k: None), (lambda *a, **k: None), (lambda *a, **k: None)
    saved = {k: sys.modules.get(k) for k in stubs}
    sys.modules.update(stubs)
    try:
        sp = importlib.util.spec_from_file_location("exllamav3.loader.gguf_config", os.path.join(V1, "exllamav3", "loader", "gguf_config.py"))
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        return m
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class _Coll:
    """the two fields of a V1 GGUFCollection the config mappers read"""
    def __init__(self, kv, vocab, tied=False):
        self.meta = kv
        self.infos = {"token_embd.weight": (None, (0, vocab))}
        if not tied:
            self.infos["output.weight"] = None


@pytest.mark.skipif(not V1, reason="KYOJIN_V1_TREE not set (V1 checkout)")
@pytest.mark.parametrize("arch", ["qwen35", "qwen35moe"])
def test_v2_hf_config_of_the_gguf_equals_v1(tmp_path, arch):
    C1 = _v1_gguf_config()
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    if arch == "qwen35":
        Q35._write(p, Q35._hf_qwen35(mtp=False), mtp=False)
    else:
        _write35moe(p, _hf_qwen35moe())
    kv = source.read_config(str(p), "gguf")["raw"]                                  # the metadata as stored (f32 eps), what both readers see
    v1 = C1._hf_config_qwen35moe(_Coll(kv, Q35.C["V"]), kv, arch)["text_config"]
    v2 = GX.hf_config(str(p))
    v2 = v2.get("text_config", v2)
    keys = [k for k in v1 if k != "model_type"]
    assert {k: v2.get(k) for k in keys} == {k: v1[k] for k in keys}


# ------------------------------------------------------------------------------------------------------------ quantised rows through the transforms
def _q8_0_bytes(w):
    """[n, k] fp32 -> GGUF Q8_0 rows (fp16 scale + 32 int8 per block), and the values they decode to"""
    b = w.reshape(w.shape[0], -1, 32).astype(np.float32)
    d = (np.abs(b).max(-1, keepdims=True) / 127).astype(np.float16)
    q = np.clip(np.round(b / np.maximum(d.astype(np.float32), 1e-8)), -127, 127).astype(np.int8)
    raw = np.concatenate([d.view(np.uint8), q.view(np.uint8)], -1).reshape(w.shape[0], -1)
    return raw, (q.astype(np.float32) * d.astype(np.float32)).reshape(w.shape)


def test_qwen35_q8_0_row_permuted_tensors_on_torch_equal_the_hf_pack(tmp_path):
    """attn_qkv / attn_gate stored Q8_0 AND row-permuted by the converter: gguf_foreign.transform re-orders the stored blocks (Tensor.loc becomes None, the bytes
    are no longer the file's), so a reader that preads the file by loc would bind the un-permuted rows. Q8_0 is per row: q8_0(rows of W)[perm] == q8_0(W[perm])."""
    hf = Q35._hf_qwen35(mtp=False)
    quant = {}
    for k in list(hf):
        if k.endswith(("in_proj_qkv.weight", "in_proj_z.weight")):
            raw, hf[k] = _q8_0_bytes(hf[k])
            assert np.array_equal(_q8_0_bytes(hf[k])[1], hf[k])                       # idempotent: the converted rows re-encode to the same values
    g = Q35._convert_qwen35(hf, dict(Q35.C), Q35.C["L"])
    tl = []
    for n, a in g.items():
        if n.endswith(("attn_qkv.weight", "attn_gate.weight")):
            raw, _ = _q8_0_bytes(a)
            quant[n] = raw
            tl.append((n, (a.shape[1], a.shape[0]), "Q8_0", raw))
        else:
            tl.append((n, tuple(reversed(a.shape)), "F32", np.ascontiguousarray(a, np.float32)))
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    SY.write_gguf(str(p), Q35._kv35(mtp=False), tl)
    a, ws = _torch_gguf(p)
    assert len(quant) == 2 * sum(1 for i in range(Q35.C["L"]) if f"blk.{i}.attn_qkv.weight" in g)
    perm = [n for n in ws.names() if ws.get(n).fmt == "q8_0" and ws.get(n).loc is None]
    assert perm                                                                       # the row-permuted q8_0 tensors are served from t.view(), not from the file
    hfc = GX.hf_config(str(p))
    b = _torch_hf(_hf_pack35(str(tmp_path / "h"), hf, hfc), hfc, "qwen3_5")
    _close(a, b)


# ------------------------------------------------------------------------------------------------------------ every ggml type on the torch binder
@pytest.mark.parametrize("tname", ["Q4_0", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "IQ4_NL", "IQ4_XS"])
def test_torch_dequant_of_the_other_ggml_types_equals_the_numpy_decoder(tname):
    """real Q4_K_M / UD files carry q5_k / q6_k / q5_1 / iq4_nl (Flash-Next: q5_1 down experts, iq4_nl PLE table): gguf_common.dequant decodes them like the vendored
    numpy decoder (ext/mlx/foreign_gguf) instead of raising NotImplementedError"""
    from kyojin_core.ext.mlx import foreign_gguf as FG
    rng = np.random.default_rng(7)
    raw = SY.random_blocks(tname, 6, 256, rng)
    want = FG.dequant(tname, raw, 256)
    got = gguf_common.dequant(torch.from_numpy(raw.reshape(-1).copy()), tname.lower(), (2, 3, 256)).numpy()
    assert got.shape == (2, 3, 256)
    np.testing.assert_array_equal(got.reshape(6, 256), want)
    with pytest.raises(NotImplementedError, match="gguf dequant of nope"):
        gguf_common.dequant(torch.zeros(4, dtype=torch.uint8), "nope", (1, 4))


# ------------------------------------------------------------------------------------------------------------ in_perm: which binders take it
def test_in_perm_is_bound_by_gguf_common_and_refused_for_the_as_stored_binders(tmp_path):
    from kyojin_core.add.errors import AddError
    p = tmp_path / "m.gguf"
    Q35._write(p, Q35._hf_qwen35(mtp=False), mtp=False)
    ws = open_weights(str(p))
    get = gguf_common.weights(ws, "cpu", [])
    assert get.binds_in_perm
    for other in (wire.raw_weights(ws), wire.torch_weights(ws, "cpu"), gguf_common.dense_or_raw(ws, "cpu")):
        assert not getattr(other, "binds_in_perm", False)
    with pytest.raises(AddError, match="input-column gather"):
        wire.refuse_in_perm(ws)
    n = next(n for n in ws.names() if "in_perm" in ws.get(n).meta)
    t = ws.get(n)
    stored = np.frombuffer(np.ascontiguousarray(t.view()).tobytes(), np.float32).reshape(t.shape)
    x = np.random.default_rng(1).standard_normal(t.shape[1]).astype(np.float32)
    np.testing.assert_allclose(get(n).float().numpy() @ x, stored @ x[t.meta["in_perm"]], rtol=1e-5, atol=1e-5)   # W_hf x_hf == W_stored x_hf[perm]


def test_load_pack_serves_the_qwen35_gguf_on_torch_ref(tmp_path):
    """the server path (graph_engine.load_pack, device cpu = torch_ref): the GGUF with a column-gathered out_proj loads (it was refused by name before) and its
    graph gives the HF logits"""
    from kyojin_core.server.graph_engine import load_pack
    hf = Q35._hf_qwen35(mtp=False)
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    Q35._write(p, hf, mtp=False)
    tokenizers = pytest.importorskip("tokenizers")
    tk = tokenizers.Tokenizer(tokenizers.models.BPE(vocab={chr(97 + i): i for i in range(Q35.C["V"] - 1)}, merges=[]))
    tk.add_special_tokens(["<|end|>"])
    tk.save(str(p.parent / "tokenizer.json"))                                          # a GGUF carries no tokenizer.json: the server reads the one beside the file
    pk = load_pack(str(p), "cpu")
    assert getattr(pk.weights, "binds_in_perm", False)
    a = _run(pk.graph, pk.weights)
    hfc = GX.hf_config(str(p))
    _close(a, _torch_hf(_hf_pack35(str(tmp_path / "h"), hf, hfc), hfc, "qwen3_5"))
