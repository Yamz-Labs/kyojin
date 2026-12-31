"""Tiny synthetic packs: one weight format x one architecture block, written as the files the server opens (numpy only).

An architecture is a table of tensors in HF space: (HF name, GGUF name, shape, role). A format turns a matrix role into stored bytes and says the exact
fp32 value of those bytes, read by the numpy reference decoders (weights/ggml_dequant, weights/vendor_input, ref/exl3), never by the code under test.
`write(dir, arch, fmt)` writes two packs: `q` (the format) and `ref` (a dense F32 pack of the same values): a loader or kernel that reads the format
wrongly gives other tokens than the reference path on `ref`."""
from __future__ import annotations

import json
import os
import string

import numpy as np

from tests.weights import foreign_synth as SY

D, FF, HD, NH, NKV, NE, V = 256, 256, 64, 4, 2, 8, 128     # 256: the K-quant super-block; every side a multiple of 128: the EXL3 Hadamard block
END = "<|end|>"
_CHARS = (string.ascii_letters + string.digits + string.punctuation + " \n")
_CHARS += "".join(chr(0x100 + i) for i in range(V - 1 - len(_CHARS)))
SIGMA = 0.06                                               # ~ 1 / sqrt(D): attention and MLP outputs stay of the order of the residual stream
MATRIX = ("embed", "head", "linear", "expert")


# ------------------------------------------------------------------------------------------------------------------------ architectures
def _hf(mt, n, **kw):
    return {"model_type": mt, "hidden_size": D, "num_hidden_layers": n, "intermediate_size": FF, "num_attention_heads": NH, "num_key_value_heads": NKV,
            "head_dim": HD, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "vocab_size": V, "max_position_embeddings": 512, "tie_word_embeddings": False,
            "hidden_act": "silu", **kw}


def _kv(arch, n, **kw):
    base = {"block_count": n, "context_length": 512, "embedding_length": D, "feed_forward_length": FF, "attention.head_count": NH,
            "attention.head_count_kv": NKV, "attention.key_length": HD, "attention.value_length": HD, "attention.layer_norm_rms_epsilon": 1e-6,
            "rope.freq_base": 10000.0, "rope.dimension_count": HD, "vocab_size": V, **kw}
    toks = list(_CHARS) + [END]
    return {"general.architecture": arch, **{f"{arch}.{k}": v for k, v in base.items()}, "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2",
            "tokenizer.ggml.tokens": toks, "tokenizer.ggml.merges": ["a b"], "tokenizer.ggml.token_type": [1] * (V - 1) + [3], "tokenizer.ggml.eos_token_id": V - 1}


def _top(pre="model."):
    return [(pre + "embed_tokens.weight", "token_embd.weight", (V, D), "embed"), (pre + "norm.weight", "output_norm.weight", (D,), "norm"),
            ("lm_head.weight", "output.weight", (V, D), "head")]


def _norms(p, b):
    return [(p + "input_layernorm.weight", b + "attn_norm.weight", (D,), "norm"), (p + "post_attention_layernorm.weight", b + "ffn_norm.weight", (D,), "norm")]


def _attn(p, b, qk=True, gate=1):
    a = p + "self_attn."
    t = [(a + "q_proj.weight", b + "attn_q.weight", (NH * HD * gate, D), "linear"), (a + "k_proj.weight", b + "attn_k.weight", (NKV * HD, D), "linear"),
         (a + "v_proj.weight", b + "attn_v.weight", (NKV * HD, D), "linear"), (a + "o_proj.weight", b + "attn_output.weight", (D, NH * HD), "linear")]
    return t + ([(a + f"{r}_norm.weight", b + f"attn_{r}_norm.weight", (HD,), "norm") for r in "qk"] if qk else [])


def _mlp(p, b):
    return [(p + f"mlp.{r}_proj.weight", b + f"ffn_{r}.weight", (FF, D) if r != "down" else (D, FF), "linear") for r in ("gate", "up", "down")]


def _moe(p, b):
    return [(p + "mlp.gate.weight", b + "ffn_gate_inp.weight", (NE, D), "router")] + \
           [(p + "mlp.experts.{E}." + f"{r}_proj.weight", b + f"ffn_{r}_exps.weight", (FF, D) if r != "down" else (D, FF), "expert") for r in ("gate", "up", "down")]


def _stack(n, layer, pre="model."):
    return _top(pre) + [t for i in range(n) for t in layer(i, f"{pre}layers.{i}.", f"blk.{i}.")]


def _gqa():
    return _hf("qwen3", 2), _kv("qwen3", 2), _stack(2, lambda i, p, b: _norms(p, b) + _attn(p, b) + _mlp(p, b))


def _sliding():
    """a window shorter than the prompt; no GGUF spelling: llama.cpp has no window key for this family"""
    return _hf("mistral", 2, sliding_window=8), None, _stack(2, lambda i, p, b: _norms(p, b) + _attn(p, b, qk=False) + _mlp(p, b))


def _moe_gqa():
    return (_hf("qwen3_moe", 2, num_experts=NE, num_experts_per_tok=2, moe_intermediate_size=FF, norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[]),
            _kv("qwen3moe", 2, **{"expert_count": NE, "expert_used_count": 2, "expert_feed_forward_length": FF, "expert_weights_norm": True}),
            _stack(2, lambda i, p, b: _norms(p, b) + _attn(p, b) + _moe(p, b)))


GDN = dict(nk=4, nv=4, dk=64, dv=64, k=4)                  # nk == nv: the llama.cpp converter then stores the rows in HF order


def _recurrent():
    """layer 0 gated delta-net, layer 1 gated GQA (qwen3_5): the recurrent state and the append KV in one pack"""
    nk, nv, dk, dv, k = (GDN[x] for x in ("nk", "nv", "dk", "dv", "k"))
    qkv = 2 * nk * dk + nv * dv

    def layer(i, p, b):
        a = p + "linear_attn."
        gdn = [(a + "in_proj_qkv.weight", b + "attn_qkv.weight", (qkv, D), "linear"), (a + "in_proj_z.weight", b + "attn_gate.weight", (nv * dv, D), "linear"),
               (a + "in_proj_a.weight", b + "ssm_alpha.weight", (nv, D), "small"), (a + "in_proj_b.weight", b + "ssm_beta.weight", (nv, D), "small"),
               (a + "conv1d.weight", b + "ssm_conv1d.weight", (qkv, 1, k), "conv"), (a + "A_log", b + "ssm_a", (nv,), "A_log"),
               (a + "dt_bias", b + "ssm_dt.bias", (nv,), "vec"), (a + "norm.weight", b + "ssm_norm.weight", (dv,), "norm"),
               (a + "out_proj.weight", b + "ssm_out.weight", (D, nv * dv), "linear")]
        t = [(h, g.replace("ffn_norm", "post_attention_norm"), s, "norm0" if r == "norm" else r) for h, g, s, r in _norms(p, b) + ([] if i == 0 else _attn(p, b, gate=2))]
        return t + (gdn if i == 0 else []) + _mlp(p, b)
    t = [(h, g, s, "norm0" if r == "norm" else r) for h, g, s, r in _top("model.language_model.")]
    text = _hf("qwen3_5_text", 2, layer_types=["linear_attention", "full_attention"], full_attention_interval=2, linear_num_key_heads=nk, linear_num_value_heads=nv,
               linear_key_head_dim=dk, linear_value_head_dim=dv, linear_conv_kernel_dim=k, attn_output_gate=True,
               rope_parameters={"rope_theta": 10000.0, "partial_rotary_factor": 1.0, "mrope_section": [12, 10, 10], "rope_type": "default"})
    kv = _kv("qwen35", 2, **{"full_attention_interval": 2, "ssm.conv_kernel": k, "ssm.state_size": dk, "ssm.group_count": nk, "ssm.time_step_rank": nv,
                             "ssm.inner_size": nv * dv, "rope.dimension_sections": [12, 10, 10, 0]})
    return {"model_type": "qwen3_5", "text_config": text, "tie_word_embeddings": False}, kv, t + [x for i in range(2) for x in layer(i, f"model.language_model.layers.{i}.", f"blk.{i}.")]


MLA = dict(q=128, kv=128, nope=64, rope=32, v=64)


def _mla():
    """layer 0 dense, layer 1 MoE + shared expert; the key names the HF dir uses are the llama.cpp ones (the family's builder reads them)"""
    q, kv, nope, rd, v = (MLA[x] for x in ("q", "kv", "nope", "rope", "v"))

    def layer(i, p, b):
        a = p + "self_attn."
        t = _norms(p, b) + [(a + "q_a_proj.weight", b + "attn_q_a.weight", (q, D), "linear"), (a + "q_a_layernorm.weight", b + "attn_q_a_norm.weight", (q,), "norm"),
                            (a + "q_b_proj.weight", b + "attn_q_b.weight", (NH * (nope + rd), q), "low"), (a + "kv_a_proj_with_mqa.weight", b + "attn_kv_a_mqa.weight", (kv + rd, D), "linear"),
                            (a + "kv_a_layernorm.weight", b + "attn_kv_a_norm.weight", (kv,), "norm"), (a + "k_b_proj.weight", b + "attn_k_b.weight", (NH, kv, nope), "k_b"),
                            (a + "v_b_proj.weight", b + "attn_v_b.weight", (NH, v, kv), "v_b"), (a + "o_proj.weight", b + "attn_output.weight", (D, NH * v), "linear")]
        if i == 0:
            return t + _mlp(p, b)
        return t + _moe(p, b) + [(p + "mlp.gate.e_score_correction_bias", b + "exp_probs_b.bias", (NE,), "vec")] + \
            [(p + f"mlp.shared_experts.{r}_proj.weight", b + f"ffn_{r}_shexp.weight", (FF, D) if r != "down" else (D, FF), "linear") for r in ("gate", "up", "down")]
    meta = {"attention.q_lora_rank": q, "attention.kv_lora_rank": kv, "attention.key_length_mla": nope + rd, "attention.value_length_mla": v, "rope.dimension_count": rd,
            "attention.key_length": kv + rd, "attention.value_length": kv, "attention.head_count_kv": 1, "leading_dense_block_count": 1, "expert_count": NE, "expert_used_count": 2, "expert_shared_count": 1,
            "expert_feed_forward_length": FF, "expert_weights_scale": 1.0, "expert_weights_norm": True, "expert_gating_func": 2}
    kvs = _kv("deepseek2", 2, **meta)
    return None, kvs, _stack(2, layer)


ARCHS = {"gqa": _gqa, "sliding": _sliding, "moe": _moe_gqa, "recurrent": _recurrent, "mla": _mla}


# ------------------------------------------------------------------------------------------------------------------------ formats
def _bf16(a):
    return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype("<u2")


def _bf16_f32(u):
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32)


def _dense(tag):
    def enc(rng, p, r, c):
        w = rng.standard_normal((r, c)).astype(np.float32) * SIGMA
        raw, val = {"F32": (w, w), "F16": (w.astype("<f2"), w.astype("<f2").astype(np.float32)), "BF16": (_bf16(w), _bf16_f32(_bf16(w)))}[tag]
        return {p + ".weight": (tag, (r, c), raw)}, val
    return enc


def _st(build):
    """a safetensors linear whose exact value weights/vendor_input reads"""
    def enc(rng, p, r, c):
        from kyojin_core.weights import vendor_input as VI
        t = build(rng, p, r, c)

        class Ck:
            config = {}

            def info(self):
                return {k: (v[0], v[1]) for k, v in t.items()}

            def raw(self, n):
                return t[n][0], t[n][1], np.asarray(t[n][2]).reshape(t[n][1])

            def f32(self, n):
                return VI.to_f32(t[n][0], self.raw(n)[2])

            def scale_f32(self, n):
                return VI.scale_to_f32(t[n][0], self.raw(n)[2])
        return t, np.asarray(VI.load_linear(Ck(), p, (128, 128)), np.float32)
    return enc


def _nib(rng, r, c):
    return rng.integers(0, 256, (r, c // 2), dtype=np.uint8)


def _e4m3(rng, shape, lo=0x30, hi=0x40):
    return rng.integers(lo, hi, shape, dtype=np.uint8)


def _nvfp4_modelopt(rng, p, r, c):
    return {p + ".weight": ("U8", (r, c // 2), _nib(rng, r, c)), p + ".weight_scale": ("F8_E4M3", (r, c // 16), _e4m3(rng, (r, c // 16))),
            p + ".weight_scale_2": ("F32", (), np.float32([SIGMA / 2]))}


def _nvfp4_compressed(rng, p, r, c):
    return {p + ".weight_packed": ("U8", (r, c // 2), _nib(rng, r, c)), p + ".weight_scale": ("F8_E4M3", (r, c // 16), _e4m3(rng, (r, c // 16))),
            p + ".weight_global_scale": ("F32", (1,), np.float32([2 / SIGMA]))}


def _mxfp4(rng, p, r, c):
    return {p + ".weight": ("U8", (r, c // 2), _nib(rng, r, c)), p + ".weight_scale": ("U8", (r, c // 32), rng.integers(121, 123, (r, c // 32), dtype=np.uint8))}


def _fp8(kind, half=False):
    """half: scales with the bits of an fp16, which the stored products hold; the others are decoded to fp16 matrices at load"""
    def build(rng, p, r, c):
        b = (rng.integers(0x20, 0x48, (r, c)) | (rng.integers(0, 2, (r, c)) << 7)).astype(np.uint8)
        name, shape = {"channel": ("weight_scale", (r, 1)), "tensor": ("weight_scale", (1,)), "block": ("weight_scale_inv", (-(-r // 128), -(-c // 128)))}[kind]
        if half:                                                # codes to the top of their range, as packs have them: scales 16 times smaller
            b += 0x20
        return {p + ".weight": ("F8_E4M3", (r, c), b), f"{p}.{name}": ("F32", shape, (rng.uniform(0.6, 1.0, shape) * SIGMA / (16 if half else 1)).astype(np.float16 if half else np.float32).astype(np.float32))}
    return build


def _exl3(bits, cb):
    def enc(rng, p, r, c):
        from kyojin_core.ref import exl3
        tr = rng.integers(-32768, 32768, (c // 16, r // 16, 16 * bits), dtype=np.int64).astype("<i2")
        suh = (rng.choice([-1.0, 1.0], c)).astype("<f2")
        svh = (rng.uniform(0.6, 1.0, r) * SIGMA).astype("<f2")
        import torch
        w = exl3.dequant(torch.from_numpy(tr), torch.from_numpy(suh), torch.from_numpy(svh), {"3inst": 0, "mcg": 1, "mul1": 2}[cb], "float32").T.contiguous().numpy()
        t = {p + ".trellis": ("I16", tr.shape, tr), p + ".suh": ("F16", (c,), suh), p + ".svh": ("F16", (r,), svh)}
        if cb != "3inst":
            t[f"{p}.{cb}"] = ("I32", (1,), np.zeros(1, "<i4"))
        return t, w
    return enc


def _affine(bits):
    """mlx group quantisation (group 64): uint32 words, bf16 scales and biases"""
    def enc(rng, p, r, c):
        q = rng.integers(0, 2 ** bits, (r, c), dtype=np.uint32)
        s = _bf16(rng.uniform(0.6, 1.0, (r, c // 64)) * SIGMA * 4 / 2 ** bits)
        b = _bf16(-_bf16_f32(s) * (2 ** bits - 1) / 2)
        per = 32 // bits
        words = np.zeros((r, c // per), np.uint32)
        for j in range(per):
            words |= q[:, j::per] << np.uint32(bits * j)
        w = q.astype(np.float32) * np.repeat(_bf16_f32(s), 64, 1) + np.repeat(_bf16_f32(b), 64, 1)
        return {p + ".weight": ("U32", words.shape, words), p + ".scales": ("BF16", s.shape, s), p + ".biases": ("BF16", b.shape, b)}, w
    return enc


# name -> (encoder, quantization_config of config.json)
ST_FORMATS = {
    "f32": (_dense("F32"), None), "f16": (_dense("F16"), None), "bf16": (_dense("BF16"), None),
    "nvfp4": (_st(_nvfp4_modelopt), {"quant_method": "modelopt", "quant_algo": "NVFP4"}),
    "nvfp4_ct": (_st(_nvfp4_compressed), {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"}),
    "mxfp4": (_st(_mxfp4), {"quant_method": "modelopt", "quant_algo": "MXFP4"}),
    "fp8_channel": (_st(_fp8("channel")), {"quant_method": "compressed-tensors", "format": "float-quantized"}),
    "fp8_channel_half": (_st(_fp8("channel", True)), {"quant_method": "compressed-tensors", "format": "float-quantized"}),
    "fp8_block_half": (_st(_fp8("block", True)), {"quant_method": "fp8", "weight_block_size": [128, 128]}),
    "fp8_tensor": (_st(_fp8("tensor")), {"quant_method": "compressed-tensors", "format": "float-quantized"}),
    "fp8_block": (_st(_fp8("block")), {"quant_method": "fp8", "weight_block_size": [128, 128]}),
    "int4_affine": (_affine(4), {"group_size": 64, "bits": 4, "mode": "affine"}), "int8_affine": (_affine(8), {"group_size": 64, "bits": 8, "mode": "affine"}),
    **{f"exl3_{k}_{cb}": (_exl3(k, cb), {"quant_method": "exl3", "bits": k}) for k, cb in ((4, "3inst"), (3, "mcg"), (2, "mul1"), (4, "mul1"), (6, "mul1"))},
}


def _gguf_matrix(tname):
    def enc(rng, r, c):
        from kyojin_core.weights import ggml_dequant as GD
        raw = SY.random_blocks(tname, r, c, rng)
        w = np.asarray(GD.dequant(tname, raw, c), np.float32)
        if tname in ("F32", "F16", "BF16"):                    # drawn at sigma 1
            w = w * SIGMA
            raw = {"F32": w, "F16": w.astype("<f2"), "BF16": _bf16(w)}[tname].view(np.uint8).reshape(r, -1)
        else:
            _, be, bb = GD.TYPES_BY_NAME[tname]
            b, at = raw.reshape(r, c // be, bb), _SCALE_AT.get(tname)
            for unit in (0.01, None):                           # first with a known scale, then with the one that gives the matrix the spread SIGMA
                s = rng.uniform(0.6, 1.0, (r, c // be)) * (unit or 0.01 * SIGMA / float(np.asarray(GD.dequant(tname, b.reshape(r, -1), c)).std()))
                if tname == "MXFP4":
                    b[..., 0] = rng.integers(121, 123, s.shape)                 # power-of-two exponent, biased by 127
                elif tname == "NVFP4":
                    b[..., :4] = rng.integers(0x0A, 0x10, (*s.shape, 4))        # one e4m3 scale per 16 weights
                elif at is not None:
                    n = np.dtype(at[1]).itemsize
                    b[..., at[0]:at[0] + n] = s.astype(at[1])[..., None].view(np.uint8)
                else:
                    SY.set_scales(tname, b, s)
                    if tname in _MIN_AT:
                        o, f = _MIN_AT[tname]
                        b[..., o:o + 2] = (s * f).astype("<f2")[..., None].view(np.uint8)
            raw = b.reshape(r, -1)
        return raw, np.asarray(GD.dequant(tname, raw, c), np.float32)
    return enc


_MIN_AT = {"Q4_1": (2, -7.5), "Q5_1": (2, -15.5), "Q2_K": (82, 1.5), "Q4_K": (2, 7.5), "Q5_K": (2, 15.5)}     # (offset, minimum / scale) that centres the weights
_SCALE_AT = {"Q8_1": (0, "<f2"), "Q8_K": (0, "<f4"), "TQ1_0": (52, "<f2"), "TQ2_0": (64, "<f2")}         # block scales foreign_synth does not set


def gguf_types():
    """every GGUF tensor type the decoder table lists as a whole-matrix type"""
    from kyojin_core.weights.ggml_dequant import DEQUANT, ROW_ONLY
    return sorted(t for t in DEQUANT if t not in ROW_ONLY)


# ------------------------------------------------------------------------------------------------------------------------ writer
def _plain(rng, shape, role):
    if role == "norm":
        return 1 + rng.standard_normal(shape).astype(np.float32) * 0.1
    if role == "norm0":                                         # zero-centred: the graph adds 1
        return rng.standard_normal(shape).astype(np.float32) * 0.1
    if role == "A_log":
        return rng.uniform(-1, 1, shape).astype(np.float32)
    return rng.standard_normal(shape).astype(np.float32) * (0.5 if role in ("router", "conv", "vec") else SIGMA)


def _tokenizer(path):
    from tokenizers import Tokenizer, decoders, models
    tk = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(_CHARS)}, merges=[]))
    tk.decoder = decoders.Fuse()
    tk.add_special_tokens([END])
    tk.save(os.path.join(path, "tokenizer.json"))


def _write_st(path, cfg, tensors):
    os.makedirs(path)
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    SY.write_safetensors(os.path.join(path, "model.safetensors"), tensors)
    _tokenizer(path)
    return path


def _to_gguf(gname, a, role):
    if role == "A_log":
        return -np.exp(a)
    if role == "conv":
        return a.reshape(a.shape[0], -1)
    return a + 1 if role == "norm0" else a


def _write_gguf(path, kv, tensors):
    os.makedirs(path)
    SY.write_gguf(os.path.join(path, "model.gguf"), kv, tensors)
    _tokenizer(path)
    return path


def write(root, arch: str, fmt: str, seed: int = 0):
    """-> (path of the pack in `fmt`, path of the dense F32 pack of the same values). `gguf:<TYPE>` writes a GGUF, any other name a safetensors directory."""
    cfg, kv, spec = ARCHS[arch]()
    gg = fmt.partition(":")[2] if fmt.startswith("gguf:") else ""
    rng = np.random.default_rng([seed, *fmt.encode()])
    enc = _gguf_matrix(gg) if gg else ST_FORMATS[fmt][0]
    q_st, ref_st, q_gg, ref_gg = {}, {}, [], []

    def f32(a):
        return ("F32", a.shape, np.ascontiguousarray(a, np.float32))

    for hf, gname, shape, role in spec:
        if role in MATRIX and gg:
            n = NE if role == "expert" else 1
            parts = [enc(rng, *shape) for _ in range(n)]
            raw, val = np.concatenate([x[0] for x in parts]), np.stack([x[1] for x in parts])
            ne = tuple(reversed(shape)) + ((NE,) if role == "expert" else ())
            q_gg.append((gname, ne, gg, raw))
            ref_gg.append((gname, ne, "F32", val))
            for e in range(n):
                ref_st[hf.replace("{E}", str(e))] = f32(val[e])
            continue
        if role in MATRIX and (role != "embed" or fmt.endswith("_affine")):       # mlx-lm quantises the token table too
            parts = []
            for e in range(NE if role == "expert" else 1):
                name = hf.replace("{E}", str(e))
                t, val = enc(rng, name[:-len(".weight")], *shape)
                parts.append(t)
                ref_st[name] = f32(val)
            if role == "expert" and fmt.endswith("_affine"):    # mlx-lm stores its experts as one stack
                for k, (tag, sh, _) in parts[0].items():
                    q_st[k.replace("experts.0.", "switch_mlp.")] = (tag, (NE, *sh), np.stack([t[k.replace("experts.0.", f"experts.{e}.")][2] for e, t in enumerate(parts)]))
            else:
                for t in parts:
                    q_st.update(t)
            continue
        a = _plain(rng, shape, role)
        ref_st[hf] = f32(a)
        if role == "embed":                                     # a quantised HF pack keeps its token table dense
            q_st[hf] = ("BF16", a.shape, _bf16(a))
            ref_st[hf] = f32(_bf16_f32(_bf16(a)))
        else:
            q_st[hf] = f32(a)
        g = _to_gguf(gname, a, role)
        for out in (q_gg, ref_gg):
            out.append((gname, tuple(reversed(g.shape)), "F32", np.ascontiguousarray(g, np.float32)))
    q, ref = os.path.join(root, "q"), os.path.join(root, "ref")
    if gg:
        _write_gguf(q, kv, q_gg)
        return q, _write_st(ref, cfg, ref_st) if cfg else _write_gguf(ref, kv, ref_gg)
    qc = ST_FORMATS[fmt][1]
    extra = {} if qc is None else {"quantization": qc} if "mode" in qc else {"quantization_config": qc}
    return _write_st(q, {**cfg, **extra}, q_st), _write_st(ref, cfg, ref_st)
