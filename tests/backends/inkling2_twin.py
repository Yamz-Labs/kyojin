# SPDX-License-Identifier: MIT
"""Synthetic twin of the Inkling 2 Mini checkpoint: the same tensor names, dtypes, layouts and quantization formats as
thinkingmachines/Inkling-2-Mini (model.llm.* names; NVFP4 U8 nibbles + F8_E4M3 scales + amax / outer_scale_denominator for
the early layers, F8_E4M3 + E8M0 U8 scales for the last layers; interleaved w13; split cross-pass queries), tiny enough for CPU tests.
Every parameter is random (queries, static conv taps and clip scales included: zero inits would hide bugs). The three consumers
(numpy reference tools/inkling2_ref.py, MLX model kyojin_mlx/inkling2.py, the transformers PR code) load the same files.

    python tools/inkling2_twin.py OUT_DIR [seed]        # writes config.json + model.safetensors
Numpy only (no mlx / torch): the safetensors writer is local because numpy has no bf16 / fp8."""
from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_table() -> np.ndarray:
    """float32 value of each of the 256 e4m3fn bytes (S.EEEE.MMM, bias 7, subnormals, 0x7F / 0xFF = NaN)."""
    t = np.zeros(256, np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        if e == 15 and m == 7:
            v = np.nan
        elif e == 0:
            v = m / 8 * 2.0 ** -6
        else:
            v = (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if s else v
    return t


E4M3 = e4m3_table()


def to_e4m3(x: np.ndarray) -> np.ndarray:
    """nearest e4m3fn byte of float32 x (ties to the lower magnitude code); NaN codes are never produced."""
    ok = np.isfinite(E4M3)
    vals, codes = E4M3[ok], np.arange(256, dtype=np.uint8)[ok]
    flat = x.reshape(-1)
    out = np.empty(flat.shape, np.uint8)
    for i in range(0, flat.size, 1 << 16):
        c = flat[i:i + (1 << 16)]
        out[i:i + c.size] = codes[np.abs(c[:, None] - vals[None, :]).argmin(1)]
    return out.reshape(x.shape)


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """uint16 bf16 bits of float32 x, round to nearest even."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def write_safetensors(path: str, tensors: dict) -> None:
    """tensors: name -> (dtype string, shape, raw bytes)."""
    header, off = {"__metadata__": {"format": "pt"}}, 0
    for k, (dt, shape, raw) in tensors.items():
        header[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, raw in tensors.values():
            f.write(raw)


TWIN = dict(hidden_size=64, num_hidden_layers=8, vocab_size=48, unpadded_vocab_size=44, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            d_rel=4, rel_extent=8, sliding_window_size=6, sconv_kernel_size=4, n_layers_per_attn_res_block=2, n_routed_experts=8,
            num_experts_per_tok=2, intermediate_size=32, route_scale=8.0, log_scaling_n_floor=4, log_scaling_alpha=0.1,
            qk_l2_clip_threshold=3.0, rel_l2_clip_threshold=1.2, mlp_gate_softcap=4.0, mlp_up_softcap=25.0, final_logit_softcapping=30.0,
            rms_norm_eps=1e-6, local_layer_ids=[0, 2, 3, 5, 6], mxfp8_from=6)
TWIN_LOOP = dict(core_start=2, core_end=6, num_passes=3, gate_rank=8, is_varloop=False)


def twin_config(vocab: int | None = None, eos: int | None = None) -> dict:
    """vocab / eos: the real tokenizer's sizes (201024 rows, unpadded 200058, eos 200006) for the serving tests; default = the tiny numbers."""
    t = {k: v for k, v in TWIN.items() if k != "mxfp8_from"}
    if vocab is not None:
        t.update(vocab_size=vocab, unpadded_vocab_size=min(vocab, 200058))
    t.update(model_type="inkling2_loop_text", torch_dtype="bfloat16", swa_head_dim=t["head_dim"], swa_num_attention_heads=t["num_attention_heads"],
             swa_num_key_value_heads=t["num_key_value_heads"], q_bias=False, o_bias=False, use_value_norm_no_gamma=True, attn_res_normalize_values=True,
             n_shared_experts=0, use_gate_bias=True,
             layer_types=["hybrid" if i not in t["local_layer_ids"] else "hybrid_sliding" for i in range(t["num_hidden_layers"])], loop_config=dict(TWIN_LOOP), model_max_length=4096)
    vis = {"model_type": "inkling2_vision", "text_hidden_size": t["hidden_size"], "temporal_patch_size": 2, "native_patch_size": 4, "adapter_merge_size": 2,
           "projection_hidden_dim": 16, "projector_bias": False, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "mlp_ratio": 2.0,
           "posemb_grid_size": 4, "layer_norm_eps": 1e-5}
    return {"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop", "eos_token_id": 3 if eos is None else eos, "text_config": t, "vision_config": vis,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}


def make_twin(out_dir: str, seed: int = 0, vocab: int | None = None, eos: int | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    cfg = twin_config(vocab, eos)
    c = cfg["text_config"]
    H, NH, NKV, HD, DR, EXT, V = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["d_rel"], c["rel_extent"], c["vocab_size"]
    E, FF, R = c["n_routed_experts"], c["intermediate_size"], c["loop_config"]["gate_rank"]
    L, KS = c["num_hidden_layers"], c["sconv_kernel_size"]
    lo, hi = c["loop_config"]["core_start"], c["loop_config"]["core_end"]
    glob = [i for i in range(L) if i not in c["local_layer_ids"]]
    T: dict = {}

    def bf16(name, x):
        T[name] = ("BF16", x.shape, to_bf16_bits(x.astype(np.float32)).tobytes())

    def f32(name, x):
        x = np.ascontiguousarray(x, np.float32)
        T[name] = ("F32", x.shape, x.tobytes())

    def lin(name, n, k, gain=1.0):
        bf16(name, rng.normal(0, gain / np.sqrt(k), (n, k)))

    def nvfp4(prefix, tag, rows, k):
        codes = rng.integers(0, 16, (E, rows, k)).astype(np.uint8)
        T[f"{prefix}{tag}_weight"] = ("U8", (E, rows, k // 2), (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8).tobytes())
        sc = to_e4m3(rng.uniform(60.0, 200.0, (E, rows, k // 16)).astype(np.float32))
        T[f"{prefix}{tag}_weight_scale"] = ("F8_E4M3", sc.shape, sc.tobytes())
        f32(f"{prefix}{tag}_weight_amax", rng.uniform(0.5, 1.5, E) * 2688.0 * 3e-4)
        f32(f"{prefix}{tag}_weight_outer_scale_denominator", np.array([2688.0]))

    def mxfp8(prefix, tag, rows, k):
        s = rng.integers(125, 129, (E, rows, k // 32)).astype(np.uint8)
        w = to_e4m3((rng.normal(0, 1.0 / np.sqrt(k), (E, rows, k)) / np.repeat(2.0 ** (s.astype(np.float32) - 127), 32, -1)).astype(np.float32))
        T[f"{prefix}{tag}_weight"] = ("F8_E4M3", w.shape, w.tobytes())
        T[f"{prefix}{tag}_weight_scale"] = ("U8", s.shape, s.tobytes())

    P = "model.llm."
    bf16(P + "embed.weight", rng.normal(0, 1.0, (V, H)))
    bf16(P + "embed_norm.weight", rng.uniform(0.7, 1.3, H))
    bf16(P + "norm.weight", rng.uniform(0.7, 1.3, H))
    lin(P + "unembed.weight", V, H, 2.0)
    for i in range(L):
        p, g = f"{P}layers.{i}.", i in glob
        a = p + "attn."
        lin(a + "wq_du.weight", NH * HD, H); lin(a + "wk_dv.weight", NKV * HD, H); lin(a + "wv_dv.weight", NKV * HD, H)
        lin(a + "wo_ud.weight", H, NH * HD); lin(a + "gate_attn.weight", NH * HD, H); lin(a + "wr_du.weight", NH * DR, H, 1.5)
        lin(a + "attn_sink_proj.weight", NH, H)
        bf16(a + "q_l2_clip.scale", rng.uniform(0.5, 2.0, (NH, HD))); bf16(a + "rel_l2_clip.scale", rng.uniform(0.5, 2.0, (NH, DR)))
        bf16(a + "rel_logits_proj.proj", rng.normal(0, 1.0, (DR, EXT if g else c["sliding_window_size"])))
        for n in ("k", "v"):
            if g:
                bf16(f"{a}{n}_sconv.static_w", rng.normal(0, 0.5, (KS, NKV * HD))); lin(f"{a}{n}_sconv.weight_proj", NKV * KS, H, 0.5)
            else:
                bf16(f"{a}{n}_sconv.weight", rng.normal(0, 0.5, (NKV * HD, 1, KS)))
        for n in (("q_input_norm", "k_input_norm", "v_input_norm") if g else ("attn_norm",)):
            bf16(f"{p}{n}.weight", rng.uniform(0.7, 1.3, H))
        bf16(p + "mlp_norm.weight", rng.uniform(0.7, 1.3, H))
        bf16(p + "attn_sconv.weight", rng.normal(0, 0.5, (H, 1, KS))); bf16(p + "mlp_sconv.weight", rng.normal(0, 0.5, (H, 1, KS)))
        lin(p + "mlp.gate.weight", E, H, 2.0)
        f32(p + "mlp.gate.bias", rng.normal(0, 0.3, E))
        (mxfp8 if i >= c.get("mxfp8_from", TWIN["mxfp8_from"]) else nvfp4)(p + "mlp.experts.", "w13", 2 * FF, H)
        (mxfp8 if i >= TWIN["mxfp8_from"] else nvfp4)(p + "mlp.experts.", "w2", H, FF)
        if lo <= i < hi:
            for n in ("attn", "k", "v", "mlp"):
                lin(f"{p}controllers.{n}.down_weight", R, 2 * H); lin(f"{p}controllers.{n}.forget_weight", H, R, 3.0); lin(f"{p}controllers.{n}.gain_weight", H, R, 3.0)
        if i > 0:                                                                       # attn_queries.N belongs to layer N + 1 (23 entries in the real file; layer 0 has none)
            f32(f"{P}attn_res.attn_queries.{i - 1}", rng.normal(0, 1.0, (3, H) if g else (H,)))
        f32(f"{P}attn_res.mlp_queries.{i}", rng.normal(0, 1.0, H))
    f32(P + "attn_res.output_query", rng.normal(0, 1.0, H))
    f32(P + "middle_cycle_cross_pass_queries", rng.normal(0, 1.0, (2 * (hi - lo), H)))
    f32(P + "middle_cycle_cross_pass_kv_queries", rng.normal(0, 1.0, (2 * (hi - lo), H)))
    write_safetensors(os.path.join(out_dir, "model.safetensors"), T)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    return cfg


if __name__ == "__main__":
    make_twin(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    print("twin written", sys.argv[1])
