# SPDX-License-Identifier: MIT
"""Torch-free config of the generic ViT tower: VitConfig (every variant point of a Qwen-VL-style tower) and KINDS (vit_kind -> fields).
Read by the one tower of graph/vision_towers.py on both backends."""
from __future__ import annotations

from dataclasses import dataclass, field

from kyojin_core.weights.ids.traits import implied_vision


@dataclass
class VitConfig:
    hidden: int
    heads: int
    depth: int
    intermediate: int
    out_hidden: int
    patch: int
    temporal_patch: int
    spatial_merge: int
    in_channels: int = 3
    num_pos_emb: int = 0                      # learned absolute table, bilinearly interpolated to the grid (0 = none)
    deepstack: tuple = ()                     # block indexes whose output feeds a DeepStack merger (tap k -> deepstack_merger_list.k)
    act: str = "gelu_pytorch_tanh"            # block MLP activation
    merger_act: str = "gelu_pytorch_tanh"     # "" = the block MLP activation (act)
    eps: float = 1e-6
    rope_theta: float = 10000.0
    prefix: str = "model.visual"
    # weight-key layout (variant points for other towers)
    k_patch: str = "patch_embed.proj"
    k_pos: str = "pos_embed"
    k_block: str = "blocks"
    k_norm1: str = "norm1"
    k_norm2: str = "norm2"
    k_attn: str = "attn"
    k_qkv: str = "qkv"                        # fused [3 * hidden, hidden]; split q_proj / k_proj / v_proj groups win when present
    k_o: str = "proj"
    k_fc1: str = "mlp.linear_fc1"
    k_fc2: str = "mlp.linear_fc2"
    k_merger: str = "merger"
    k_deepstack: str = "deepstack_merger_list"
    k_mnorm: str = "norm"                     # "" = the merger has no norm
    k_mfc1: str = "linear_fc1"
    k_mfc2: str = "linear_fc2"
    merger_postshuffle_norm: bool = False     # final merger: LayerNorm per patch (hidden) then merge; DeepStack mergers: after the merge
    # variant points beyond Qwen-VL (the defaults keep the Qwen path)
    norm: str = "layer"                       # block / post norms: "layer" (LayerNorm, bias optional) | "rms" (RMSNorm)
    qk_norm: bool = False                     # per-head RMSNorm of q / k after the projection, before the rope (keys attn.q_norm / attn.k_norm)
    qkv_bias_from_fused: bool = True          # split q / k / v groups without a bias of their own take the rows of the stored fused qkv bias
    mlp: str = "plain"                        # "plain": fc2(act(fc1(x))) | "swiglu": down(clamp(act(gate(x)), up(x)))
    mlp_limit: float = 0.0                    # swiglu clamp limit L (0 = none)
    mlp_clamp: str = "post"                   # "post": min(act(g), L) * clip(u, +-L) (the fused activation kernel) | "pre": act(min(g, L)) * clip(u, +-L)
    k_gate: str = "mlp.gate_proj"
    k_up: str = "mlp.up_proj"
    k_down: str = "mlp.down_proj"
    k_post_norm: str = ""                     # norm on every patch row after the blocks ("" = none)
    merger: str = "qwen"                      # "qwen": norm + merge + fc1 / act / fc2 | "downsample": merge linear (k = s = merge Conv2d,
                                              # rows merge-major) -> proj -> LayerNorm -> merger_act -> swiglu (merger_limit, merger_clamp)
    k_downsample: str = "downsample"
    k_mproj: str = "proj"
    merger_eps: float = 1e-6
    merger_limit: float = 0.0
    merger_clamp: str = "pre"
    attn_block: int = 4096                    # query rows per attention call (bounds the score memory of large images)
    # variant points of CLIP-style towers (the defaults keep the Qwen path)
    patch_in: str = "ctpp"                    # patch vector order the patch weight reads: "ctpp" (conv [out, C, t, p, p]) | "ppc" (Linear over
                                              # channels-last pixels [p, p, C]; permuted to C, p, p at load, t = 1)
    pos_interp: str = "linspace"              # learned pos table resample: "linspace" (corners on corners) | "half_pixel" (bilinear,
                                              # align_corners=False, border clamp: F.interpolate's default)
    k_cls: str = ""                           # learned class row put in front of each frame's patches ("" = none); dropped before the merger
    k_cls_pos: str = ""                       # its learned position row (added to it)
    k_pre_norm: str = ""                      # norm on every row after the embeddings, before the blocks ("" = none)
    k_ls1: str = ""                           # layer scale: per-channel gamma on the attention branch ("" = none)
    k_ls2: str = ""                           # ... and on the MLP branch
    rope_style: str = "halves_hw"             # "halves_hw": angles [h, w] rotated by halves (NEOX) | "pairs_wh": angles [w, h], each angle on an
                                              # interleaved channel pair
    rope_pos_base: int = 0                    # row / col of the first patch in the rope grid (1 when a class row sits at (0, 0))
    pp_resize: str = "smart"                  # preprocess: "smart" (smart_resize) | "pad" (no resize under max_pixels: pad right / bottom to
                                              # multiples of patch * merge with pp_pad_fill, in raw pixel units, before rescale / normalize)
    pp_pad_fill: float = 0.0
    pp_max_pixels: int = 0                    # the kind's own pixel cap (0 = the processor config's max_pixels)
    compute: str = "f16"                      # tower matmul / attention dtype: "f16" | "f32" | "f32_split" (f32 with exact products on matrix
                                              # units that truncate fp32 operands to ~10 mantissa bits: backends/mlx_vision/towers._mm_split)
    pos_skip: int = 0                         # leading rows of the learned position table that are no patch slot (a class slot)
    pp_raster: bool = False                   # patches in plain raster order (the merger is a strided conv over the grid)
    pp_row_newline: bool = False              # every merged row ends with one extra (newline) token
    pp_resample: int = 0                      # the kind's resize filter (PIL number); 0 = the processor config's
    extra: dict = field(default_factory=dict)

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def merge_rows(self) -> int:
        return self.spatial_merge ** 2

    @classmethod
    def from_hf(cls, vc: dict, **over) -> "VitConfig":
        """HF vision_config (Qwen3-VL / Qwen3.5 / Qwen4Exp: the V1 read_qwen3_vl_vision_config fields; other spellings via VC_ALIASES)"""
        vc = implied_vision(canonical(vc))                                       # + what the model_type implies (weights/ids/traits: vit_kind, hidden_act)
        kw = dict(hidden=vc["hidden_size"], heads=vc["num_heads"], depth=vc["depth"], intermediate=vc["intermediate_size"],
                  out_hidden=vc["out_hidden_size"], patch=vc["patch_size"], temporal_patch=vc["temporal_patch_size"],
                  spatial_merge=vc["spatial_merge_size"], in_channels=vc.get("in_channels", 3),
                  num_pos_emb=vc.get("num_position_embeddings", 0), deepstack=tuple(vc.get("deepstack_visual_indexes") or ()),
                  act=vc.get("hidden_act", "gelu_pytorch_tanh"))
        if vc.get("rms_norm_eps") is not None:
            kw["eps"] = float(vc["rms_norm_eps"])
        elif vc.get("layer_norm_eps") is not None:
            kw["eps"] = float(vc["layer_norm_eps"])
        if vc.get("swiglu_limit"):
            kw["mlp_limit"] = kw["merger_limit"] = float(vc["swiglu_limit"])
        if vc.get("rope_theta"):
            kw["rope_theta"] = float(vc["rope_theta"])
        kw.update(KINDS.get(str(vc.get("vit_kind") or ""), {}))
        kw.update(over)
        return cls(**kw)


# vision_config "vit_kind" (given, or implied by its model_type: weights/ids/traits) -> the VitConfig fields of that tower kind (data only)
# vision_config.model_type values the config-driven ViT serves (besides the vit kind names and the ids implying a vit_kind)
VIT_MODEL_TYPES = ("qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe", "qwen3_5_vision", "qwen3_5_moe_vision", "qwen4_exp", "qwen4_exp_vision",
                   "qwen4_moe", "qwen4_moe_vision")

KINDS = {
    # rms norms + q/k norm + SwiGLU block (clamped before the activation) + downsample merger. Truth source: the transformers class the
    # vision model_type names (tests/vision/test_vit_glm_hf.py). V1 differed twice: it dropped the fused qkv bias (split exl3 q/k/v
    # loaded with key + ".bias") and clamped the block MLP after the activation (fused silu_mul kernel)
    "rms_qknorm_swiglu_downsample": dict(norm="rms", qk_norm=True, mlp="swiglu", mlp_clamp="pre", k_post_norm="post_layernorm", merger="downsample",
                             k_mnorm="post_projection_norm", merger_act="gelu_exact", merger_clamp="pre"),
    # CLIP-style backbone: Linear patch embed on channels-last pixels, learned pos grid (half-pixel bilinear), a class row per image, pre
    # LayerNorm, layer-scaled blocks, axial rope on interleaved pairs (class row at (0, 0), patches from 1), plain gelu MLP; merger = merge
    # rows then fc1 / gelu / fc2 without a norm; images padded (not resized) to the merge grid with -1 before normalize. Truth source: the
    # transformers class the vision model_type names (keys as stored in the pack, i.e. before its checkpoint renames).
    "cls_layerscale_pairrope_pad": dict(
        prefix="model.visual", k_patch="backbone.embeddings.patch_embedding", patch_in="ppc", temporal_patch=1,
        k_pos="backbone.embeddings.position_embedding", pos_interp="half_pixel",
        k_cls="backbone.embeddings.class_embedding", k_cls_pos="backbone.embeddings.cls_position_embedding",
        k_pre_norm="backbone.ln_pre", k_block="backbone.layers", k_norm1="ln_1", k_norm2="ln_2", k_attn="self_attn", k_o="out_proj",
        k_ls1="ls_1.gamma", k_ls2="ls_2.gamma", k_fc1="mlp.c_fc", k_fc2="mlp.c_proj",
        rope_style="pairs_wh", rope_pos_base=1, k_merger="", k_mnorm="", k_mfc1="proj_in", k_mfc2="proj_out",
        merger_act="", pp_resize="pad", pp_pad_fill=-1.0, pp_max_pixels=2560 * 2560,
        compute="f32_split"),                 # real 23-layer tower vs transformers fp32 (448^2 image), worst row cos: f16 0.99984, f32 on a
                                              # truncating matrix unit 0.99970, f32_split 1.0000000 (max |diff| 1.5e-5)
    # RMS-free SigLIP2-shaped blocks (LayerNorm, split biased q / k / v, no rope), learned grid after a class slot resampled with the
    # (n + 0.1) / side scale, merger = RMSNorm -> merge x merge strided conv -> GELU -> 1 x 1 conv, a learned newline token after every
    # merged row. Truth source: the transformers class the vision model_type names.
    "nope_conv_newline": dict(
        prefix="vit", k_patch="embeddings.patch_embedding", temporal_patch=1, k_pos="embeddings.position_embedding",
        pos_interp="half_pixel_offset", pos_skip=1, num_pos_emb=16384, k_block="layers", k_norm1="input_layernorm",
        k_norm2="post_attention_layernorm", k_attn="self_attn", k_o="o_proj", k_fc1="mlp.dense_h_to_4h", k_fc2="mlp.dense_4h_to_h",
        rope_style="none", act="gelu_exact", merger="conv_newline", k_merger="perceive", k_mfc1="proj.0", k_mfc2="proj.2",
        merger_act="gelu_exact", pp_raster=True, pp_row_newline=True,
        pp_resample=3),                        # BICUBIC: the reference never passes the pack's `resample: 1` (transformers forces it too)
}
# vision_config key -> other spellings of it (HF attribute_map style), and keys derived from others when absent
VC_ALIASES = {"num_heads": ("num_attention_heads",), "depth": ("num_hidden_layers",), "patch_size": ("native_patch_size",),
              "spatial_merge_size": ("adapter_merge_size",), "out_hidden_size": ("text_hidden_size",)}


def canonical(vc: dict) -> dict:
    """vc with the canonical key names from_hf and the preprocess read filled in from their aliases (a new dict when anything is added):
    intermediate_size = hidden_size * mlp_ratio, num_position_embeddings = posemb_grid_size ** 2"""
    add = {}
    for k, alts in VC_ALIASES.items():
        if k not in vc:
            v = next((vc[a] for a in alts if a in vc), None)
            if v is not None:
                add[k] = v
    if "intermediate_size" not in vc and "mlp_ratio" in vc and "hidden_size" in vc:
        add["intermediate_size"] = int(vc["hidden_size"] * vc["mlp_ratio"])
    if "num_position_embeddings" not in vc and vc.get("posemb_grid_size"):
        add["num_position_embeddings"] = int(vc["posemb_grid_size"]) ** 2
    return {**vc, **add} if add else vc

