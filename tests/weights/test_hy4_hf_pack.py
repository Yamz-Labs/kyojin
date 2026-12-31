"""A tiny random Hy4 written once as a GGUF and once as a Hugging Face checkpoint (its own names, fused MLA keys / values, split n-gram tables, config.json):
both packs, opened the way the engine opens them, give the same logits. Every mechanism of the family is on: streams, n-gram rows, windowed and full
MLA, indexer, latent experts."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.add import wire  # noqa: E402
from kyojin_core.backends import torch_ref as T  # noqa: E402
from kyojin_core.backends import torch_weights_backend as gguf_common  # noqa: E402
from kyojin_core.backends.torch_serve import dense_or_raw  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.weights import hf_config as HC  # noqa: E402
from kyojin_core.weights import nvfp4 as NV  # noqa: E402
from kyojin_core.weights import vendor_input as VI  # noqa: E402
from kyojin_core.weights.pack_descriptor import PackDescriptor  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.weights import foreign_synth as SY  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
IDS = [3, 17, 5, 40, 22, 9, 31, 2, 11, 46, 47, 5, 40, 22, 1, 0, 3, 17, 5, 40, 8, 30]
H, V, I, MI, LAT, NE, HC4, KV, Q, NOPE, ROPE, VD, IH, ID, NG, HP, ED = 32, 48, 48, 64, 32, 6, 4, 16, 20, 4, 4, 8, 2, 8, 3, 8, 2
KINDS = ["deepseek_sparse_attention", "deepseek_sparse_attention", "sliding_attention", "sliding_attention"]
HEADS = [2, 2, 4, 4]
ENGRAM = {2: [[53, 59, 61, 67, 71, 73, 79, 83], [89, 97, 101, 103, 107, 109, 113, 127]], 4: [[131, 137, 139, 149, 151, 157, 163, 167], [173, 179, 181, 191, 193, 197, 199, 211]]}
LUT = np.minimum(np.arange(V - 2), 40).astype(np.int32)


def config():
    c = json.load(open(os.path.join(HERE, "fixtures", "hy41_flash_config.json")))
    c = {k: v for k, v in wire.flatten_config(c).items() if k != "text_model_type"}
    c.pop("quantization_config", None)
    rope = {k: {"rope_theta": v, "rope_type": "default"} for k, v in (("sliding_attention", 10000), ("deepseek_sparse_attention", 1000000))}
    return dict(c, model_type="hy_v4_flash", num_hidden_layers=4, hidden_size=H, vocab_size=V, intermediate_size=I, moe_intermediate_size=MI, routed_expert_hidden_size=LAT,
                n_routed_experts=NE, num_experts_per_tok=2, kv_lora_rank=KV, q_lora_rank=Q, qk_nope_head_dim=NOPE, qk_rope_head_dim=ROPE, qk_head_dim=NOPE + ROPE,
                v_head_dim=VD, swa_qk_head_dim=NOPE + ROPE, swa_qk_nope_head_dim=NOPE, swa_qk_rope_head_dim=ROPE, swa_v_head_dim=VD, num_attention_heads=2,
                num_key_value_heads=2, swa_num_attention_heads=4, sliding_window=5, layer_types=KINDS, rope_parameters=rope, compressed_indexer_num_attention_heads=IH,
                compressed_indexer_head_dim=ID, compressed_indexer_candidate_topk=8, engram_layer_ids=[2, 4], engram_n_embed_per_ngram=ED * HP,
                engram_layer_head_vocab_sizes={str(k): v for k, v in ENGRAM.items()}, engram_pad_id=V - 1)


def nvfp4(r, n, k):
    """one ModelOpt NVFP4 matrix: (its three stored tensors by suffix, its values, exact in bf16)"""
    w, s, g = r.integers(0, 256, (n, k // 2), dtype=np.uint8), r.integers(0x28, 0x38, (n, k // 16), dtype=np.uint8), np.float32(0.25)
    return {"weight": w, "weight_scale": s.view(np.int8), "weight_scale_2": np.array(g)}, VI.dequant_nvfp4(w, s, float(g))


def weights(packed=False):
    """(GGUF tensors, HF tensors) of one random model; the HF side is written in the checkpoint's own layout, its experts in NVFP4 when `packed`"""
    r = np.random.default_rng(5)
    w = lambda *s, k=0.25: (r.standard_normal(s) * k).astype(np.float32)
    one = lambda *s: (1 + 0.1 * r.standard_normal(s)).astype(np.float32)
    g, h, tables = {}, {}, []

    def both(gn, hn, a):
        g[gn], h[hn] = a, a
    both("token_embd.weight", "model.embed_tokens.weight", w(V, H, k=1))
    both("output_norm.weight", "model.norm.weight", one(H))
    both("output.weight", "lm_head.weight", w(V, H))
    for s, a in (("base", w(4)), ("fn", w(4, 4 * H)), ("scale", one(1))):
        both(f"output_hc_{s}.weight", f"model.hc_head.hc_head_{s}", a)
    for i, nh in enumerate(HEADS):
        B, M = f"blk.{i}.", f"model.layers.{i}."
        A = M + "self_attn."
        for gn, hn, a in (("attn_norm.weight", "input_layernorm.weight", one(H)), ("ffn_norm.weight", "post_attention_layernorm.weight", one(H)),
                          ("post_attention_norm.weight", "self_attn.post_proj_norm.weight", one(H)),
                          ("post_ffw_norm.weight", f"mlp.{'combine_output_norm' if i else 'post_fc2_norm'}.weight", one(H)),
                          ("attn_q_a.weight", "self_attn.q_a_proj.weight", w(Q, H)), ("attn_q_a_norm.weight", "self_attn.q_a_layernorm.weight", one(Q)),
                          ("attn_q_b.weight", "self_attn.q_b_proj.weight", w(nh * (NOPE + ROPE), Q)), ("attn_kv_a_mqa.weight", "self_attn.kv_a_proj_with_mqa.weight", w(KV + ROPE, H)),
                          ("attn_kv_a_norm.weight", "self_attn.kv_a_layernorm.weight", one(KV)), ("attn_output.weight", "self_attn.o_proj.weight", w(H, nh * VD)),
                          ("attn_gate.weight", "self_attn.linear_gate.weight", w(nh * VD, H)), ("attn_sinks.weight", "self_attn.learnable_sink_param", w(nh))):
            both(B + gn, M + hn, a)
        kv_b = w(nh, NOPE + VD, KV)                                                  # per head: the key rows, then the value rows
        h[A + "kv_b_proj.weight"] = kv_b.reshape(-1, KV)
        g[B + "attn_k_b.weight"], g[B + "attn_v_b.weight"] = kv_b[:, :NOPE].transpose(0, 2, 1), kv_b[:, NOPE:]
        for site, hs in (("attn", "attn"), ("ffn", "mlp")):
            for s, a in (("base", w(8)), ("fn", w(8, 4 * H)), ("scale", one(2))):
                both(f"{B}hc_{site}_{s}.weight", f"{M}hc_{hs}_layer.hc_pre.hc_{s}", a)
        if KINDS[i] != "sliding_attention":
            X = A + "compressed_indexer."
            for gn, hn, a in (("indexer.attn_q_b.weight", "query_projection.weight", w(IH * ID, Q)), ("indexer.attn_k.weight", "token_key_projection.weight", w(ID, H)),
                              ("indexer.k_norm.weight", "token_key_norm.weight", one(ID)), ("indexer.proj.weight", "head_weight_projection.weight", w(IH, H)),
                              ("indexer_compressor_ape.weight", "intra_group_ape", w(4, ID)), ("indexer_compressor_gate.weight", "key_gate_projection.weight", w(ID, ID)),
                              ("indexer_compressor_norm.weight", "key_norm.weight", one(ID)), ("indexer_compressor_value.weight", "key_value_projection.weight", w(ID, ID))):
                both(B + gn, X + hn, a)
        if i == 0:
            for p, a in (("gate", w(I, H)), ("up", w(I, H)), ("down", w(H, I))):
                both(f"{B}ffn_{p}.weight", f"{M}mlp.{p}_proj.weight", a)
        else:
            both(B + "ffn_gate_inp.weight", M + "mlp.gate.weight", w(NE, H)); both(B + "exp_probs_b.bias", M + "mlp.gate.e_score_correction_bias", w(NE, k=0.05))
            both(B + "ffn_routed_down.weight", M + "mlp.routed_expert_down_proj.weight", w(LAT, H)); both(B + "ffn_routed_up.weight", M + "mlp.routed_expert_up_proj.weight", w(H, LAT))
            for p, s, sh in (("gate", (NE, MI, LAT), (MI, H)), ("up", (NE, MI, LAT), (MI, H)), ("down", (NE, LAT, MI), (H, MI))):
                both(f"{B}ffn_{p}_shexp.weight", f"{M}mlp.shared_experts.{p}_proj.weight", w(*sh))
                if packed:
                    parts, e = zip(*(nvfp4(r, *s[1:]) for _ in range(NE)))
                    h.update({f"{M}mlp.experts.{j}.{p}_proj.{k}": a for j, q in enumerate(parts) for k, a in q.items()})
                else:
                    e = (r.integers(-48, 49, s) / 64).astype(np.float32)             # exact in bf16, which the GGUF loader serves experts in
                    h.update({f"{M}mlp.experts.{j}.{p}_proj.weight": e[j] for j in range(NE)})
                g[f"{B}ffn_{p}_exps.weight"] = np.stack(e)
        if i + 1 in ENGRAM:
            G, n = M + "engram_layer.", 2 * HP * ED
            kv, b, nq, nk = w(5, H, n), w(5, H), one(HC4, H), one(HC4, H)
            ln, sc = one(2 * HP, ED), w(HC4, H)
            both(B + "engram_pre_gamma.weight", G + "unified_pre_gamma", w(H))
            g.update({B + "engram_kv.weight": kv.reshape(-1, n), B + "engram_kv_b.weight": b, B + "engram_gate.weight": nq * nk, B + "engram_lookup_norm.weight": ln, B + "engram_hc_scale.weight": sc})
            for j in range(5):
                q = f"key_projs.{j}" if j < 4 else "value_proj"
                h[f"{G}{q}.weight"], h[f"{G}{q}.bias"] = kv[j], b[j]
            for j in range(HC4):
                h[f"{G}norm_query.{j}.weight"], h[f"{G}norm_key.{j}.weight"], h[f"{G}unified_per_hc_scales.{j}"] = nq[j], nk[j], sc[j]
            h.update({f"{G}lookup_per_head_norms.{j}.weight": ln[j] for j in range(2 * HP)})
            tables.append(w(sum(map(sum, ENGRAM[i + 1])), ED, k=1))
            h[G + "multi_head_embedding.embedding.weight"], h[G + "lookup_table"] = tables[-1], LUT
    g["per_layer_token_embd.weight"] = np.concatenate(tables)
    return g, h


def gguf_meta():
    """the metadata a converter writes for this model, spelled out here (not through the code under test), but for the hash tables"""
    ng = HC.ngram_tables(dict(config(), engram_token_map=LUT))
    m = {"block_count": 4, "context_length": 4096, "embedding_length": H, "feed_forward_length": I, "attention.head_count_kv": 1, "attention.head_count": HEADS,
         "attention.layer_norm_rms_epsilon": 1e-5, "expert_count": NE, "expert_used_count": 2, "leading_dense_block_count": 1, "vocab_size": V, "attention.q_lora_rank": Q,
         "attention.kv_lora_rank": KV, "attention.key_length_mla": NOPE + ROPE, "attention.value_length_mla": VD, "expert_feed_forward_length": MI, "expert_shared_count": 1,
         "expert_weights_scale": 3.998, "expert_weights_norm": True, "rope.dimension_count": ROPE, "expert_gating_func": 2, "swiglu_clamp_exp": [10.0] * 4,
         "hyper_connection.count": 4, "hyper_connection.epsilon": 1e-6, "hyper_connection.magnitude": 2.0, "attention.indexer.head_count": IH, "attention.indexer.key_length": ID,
         "attention.indexer.top_k": 8, "attention.indexer.types": [True, True, False, False], "attention.indexer.kpool": 4, "attention.indexer.kpool_select_tail": True,
         "rope.freq_base": 1000000.0, "rope.freq_base_swa": 10000.0, "attention.sliding_window": 5, "attention.sliding_window_pattern": [False, False, True, True],
         "expert_latent_length": LAT, "nextn_predict_layers": 0, "ple.layers": [1, 3], "ple.ngram_size": NG, "ple.heads_per_ngram": HP, "embedding_length_per_layer_input": ED,
         "ple.layer_multipliers": ng["multipliers"], "ple.head_offsets": ng["offsets"], "ple.head_vocab_sizes": ng["primes"], "engram.pad_token_id": V - 1,
         "engram.token_map": [*LUT.tolist(), V - 2, V - 1]}
    return {"general.architecture": "hy_v4_flash", **{"hy_v4_flash." + k: v for k, v in m.items()}}


DTYPES = {"int32": "I32", "uint8": "U8", "int8": "F8_E4M3", "float32": "F32"}


@pytest.fixture(scope="module", params=["float", "nvfp4"])
def packs(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("hy4")
    g, h = weights(request.param == "nvfp4")
    SY.write_gguf(str(d / "m.gguf"), gguf_meta(), [(n, tuple(reversed(a.shape)), "F32", np.ascontiguousarray(a, np.float32)) for n, a in g.items()])
    (d / "hf").mkdir()
    SY.write_safetensors(str(d / "hf" / "model.safetensors"), {n: (DTYPES[str(a.dtype)], a.shape, np.ascontiguousarray(a)) for n, a in h.items()})
    (d / "hf" / "config.json").write_text(json.dumps(config()))
    return str(d / "m.gguf"), str(d / "hf")


class Ref(T.TorchRef):
    """the CPU reference plus a decoder of the NVFP4 matrices the loader hands out packed (the cards read them as stored)"""
    packed = 0

    def linear(self, x, *, weight, **kw):
        if getattr(weight, "fmt", None) == "nvfp4":
            Ref.packed += 1
            weight = torch.from_numpy(NV.dense_rows(*NV.stored_parts(weight), 0, int(weight.shape[0])))
        return super().linear(x, weight=weight, **kw)


def torch_logits(pack, split=None, device_loader=False):
    desc = PackDescriptor.from_path(pack)
    ws = wire.open_ws(pack, desc.config)
    g = build(desc.graph_cfg(), wire.graph_names(ws, desc.config))
    if desc.format == "gguf":
        W = gguf_common.weights(ws, "cpu", [w for n in g.nodes if n.block == "moe_experts" for w in n.weights.values()])
    else:                                            # device_loader: the one CUDA and ROCm use for a safetensors pack
        W = dense_or_raw(ws, "cpu", g, Ref()) if device_loader else wire.torch_weights(ws, "cpu")
    ex, out = Executor(g, Ref(), W, T.new_state), []
    for a, b in ([(0, len(IDS))] if split is None else [(0, split)] + [(i, i + 1) for i in range(split, len(IDS))]):
        out.append(ex.run(tokens=torch.tensor(IDS[a:b]), pos=torch.arange(a, b), head_rows="all")["logits"].float().numpy())
    return np.concatenate(out)


@pytest.mark.parametrize("device_loader", [False, True])
@pytest.mark.parametrize("split", [None, 13])
def test_the_hf_pack_computes_what_the_gguf_does(packs, split, device_loader):
    nv = any(n.endswith(".weight_scale_2") for n in open_weights(packs[1], family="hy4").unmapped())
    if nv and not device_loader:
        pytest.skip("the reference loader reads float packs")
    Ref.packed = 0
    a, b = torch_logits(packs[0], split), torch_logits(packs[1], split, device_loader)
    assert bool(Ref.packed) == nv
    assert a.shape == (len(IDS), V) and np.isfinite(a).all() and a.std() > 1e-3
    np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-5 * float(np.abs(a).max()))


def test_every_text_tensor_of_the_hf_pack_is_read(packs):
    ws = open_weights(packs[1], family="hy4")
    left = {n for n in ws.unmapped() if ".lookup_table" not in n and ".engram_layer." not in n and "kv_b_proj" not in n and ".weight_scale" not in n}
    assert not left


def test_the_disk_tables_are_not_counted_as_device_memory(packs, monkeypatch):
    from kyojin_core.weights import residency
    monkeypatch.setattr(residency, "PACK_BYTES", 0)
    monkeypatch.setattr(residency, "PACK_DEVICE_BYTES", 0)
    table = sum(sum(map(sum, v)) for v in ENGRAM.values()) * ED * 4
    for pack in packs:
        files = [pack] if os.path.isfile(pack) else [os.path.join(pack, "model.safetensors")]
        size = residency.set_pack(files, open_weights(pack, family="hy4"))
        assert size == sum(map(os.path.getsize, files)) and residency.PACK_DEVICE_BYTES == size - table
        ws = open_weights(pack, family="hy4")                            # the same rule by tensor (the MLX loader's memory wait): no stored part of the table is left in
        parts = [n for n in ws.names() if "multi_head_embedding" in n] + ws.ssd_tables()
        assert residency.device_bytes(ws, parts, ws.ssd_tables()) == 0 and len(parts) == (3 if os.path.isdir(pack) else 1)


def mlx_logits(pack):
    """the pack through the MLX loader (fused linears, stored NVFP4), on MLX's CPU device with an fp32 stream"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    W = MlxPackWeights(pack, family="hy4")
    g = build(PackDescriptor.from_path(pack, config_json_first=True).graph_cfg(), set(W.names()))
    W.plan_fusion(g)
    be = MLXBackend()
    be.__dict__["_stream"] = mx.float32
    y = Executor(g, be, W, new_state).run(tokens=mx.array(IDS), pos=mx.arange(len(IDS)), head_rows="all")["logits"]
    y = np.array(y.astype(mx.float32))
    mx.set_default_device(dev)
    return y


def test_the_mlx_loader_computes_the_reference(packs):
    want = torch_logits(packs[0])
    gap = [float(np.abs(mlx_logits(p) - want).max() / np.abs(want).max()) for p in packs]
    nv = any(n.endswith(".weight_scale_2") for n in open_weights(packs[1], family="hy4").unmapped())
    assert gap[0] < 1e-5 and gap[1] < (2e-3 if nv else 1e-5), gap        # the packed weights are read exactly, their expert kernel rounds more
