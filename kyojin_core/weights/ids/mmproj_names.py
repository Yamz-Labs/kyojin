# SPDX-License-Identifier: MIT
"""Data table: mmproj (llama.cpp projector GGUF) tensor names -> HF vision-tower keys, per clip.projector_type, and the image marker token texts.
Add a projector layout by adding one row to PROJECTORS."""
from __future__ import annotations

# projector_type -> (vision_config.model_type the tower registry knows, [(regex over the mmproj tensor name, HF key template below the prefix)])
_BLK = [(r"v\.blk\.(\d+)\.ln1\.(\w+)", "blocks.{0}.norm1.{1}"), (r"v\.blk\.(\d+)\.ln2\.(\w+)", "blocks.{0}.norm2.{1}"),
        (r"v\.blk\.(\d+)\.attn_qkv\.(\w+)", "blocks.{0}.attn.qkv.{1}"), (r"v\.blk\.(\d+)\.attn_out\.(\w+)", "blocks.{0}.attn.proj.{1}"),
        (r"v\.blk\.(\d+)\.ffn_up\.(\w+)", "blocks.{0}.mlp.linear_fc1.{1}"), (r"v\.blk\.(\d+)\.ffn_down\.(\w+)", "blocks.{0}.mlp.linear_fc2.{1}"),
        (r"v\.patch_embd\.weight", "patch_embed.proj.weight"), (r"v\.patch_embd\.bias", "patch_embed.proj.bias"),
        (r"v\.position_embd\.weight", "pos_embed.weight")]
PROJECTORS = {
    "qwen3vl_merger": ("qwen3_vl", _BLK + [
        (r"v\.post_ln\.(\w+)", "merger.norm.{0}"), (r"mm\.0\.(\w+)", "merger.linear_fc1.{0}"), (r"mm\.2\.(\w+)", "merger.linear_fc2.{0}"),
        (r"v\.deepstack\.(\d+)\.norm\.(\w+)", "deepstack_merger_list.{0}.norm.{1}"),
        (r"v\.deepstack\.(\d+)\.fc1\.(\w+)", "deepstack_merger_list.{0}.linear_fc1.{1}"),
        (r"v\.deepstack\.(\d+)\.fc2\.(\w+)", "deepstack_merger_list.{0}.linear_fc2.{1}")]),
    # CLIP-style tower: class row, split q / k / v, layer scale, pre LayerNorm, no-norm 2-linear merger. Served by the generic tower under its
    # vit kind name (vision/vit_config.py KINDS); the 3rd item = vision_config keys the mmproj has no kv for (exact GELU)
    "cls_layerscale_pairrope_pad": ("cls_layerscale_pairrope_pad", [
        (r"v\.blk\.(\d+)\.ln1\.(\w+)", "backbone.layers.{0}.ln_1.{1}"), (r"v\.blk\.(\d+)\.ln2\.(\w+)", "backbone.layers.{0}.ln_2.{1}"),
        (r"v\.blk\.(\d+)\.attn_q\.(\w+)", "backbone.layers.{0}.self_attn.q_proj.{1}"),
        (r"v\.blk\.(\d+)\.attn_k\.(\w+)", "backbone.layers.{0}.self_attn.k_proj.{1}"),
        (r"v\.blk\.(\d+)\.attn_v\.(\w+)", "backbone.layers.{0}.self_attn.v_proj.{1}"),
        (r"v\.blk\.(\d+)\.attn_out\.(\w+)", "backbone.layers.{0}.self_attn.out_proj.{1}"),
        (r"v\.blk\.(\d+)\.ls1\.weight", "backbone.layers.{0}.ls_1.gamma"), (r"v\.blk\.(\d+)\.ls2\.weight", "backbone.layers.{0}.ls_2.gamma"),
        (r"v\.blk\.(\d+)\.ffn_up\.(\w+)", "backbone.layers.{0}.mlp.c_fc.{1}"),
        (r"v\.blk\.(\d+)\.ffn_down\.(\w+)", "backbone.layers.{0}.mlp.c_proj.{1}"),
        (r"v\.patch_embd\.(\w+)", "backbone.embeddings.patch_embedding.{0}"),      # conv [out, C, p, p]: the tower reads it as is
        (r"v\.position_embd\.weight", "backbone.embeddings.position_embedding"),
        (r"v\.class_embd", "backbone.embeddings.class_embedding"),
        (r"v\.class_position_embd\.weight", "backbone.embeddings.cls_position_embedding"),
        (r"v\.pre_ln\.(\w+)", "backbone.ln_pre.{0}"), (r"mm\.1\.(\w+)", "proj_in.{0}"), (r"mm\.2\.(\w+)", "proj_out.{0}")],
        {"vit_kind": "cls_layerscale_pairrope_pad", "hidden_act": "gelu_exact"}),
}
# a layout whose clip projector_type has no row above is recognised by tensors only it has (PROJECTORS key -> names that must all be present)
SIGNATURES = {"cls_layerscale_pairrope_pad": ("v.class_embd", "v.blk.0.ls1.weight", "v.blk.0.attn_q.weight", "mm.1.weight", "mm.2.weight")}
# placeholder / boundary token texts the chat template writes around an image -> the config.json key the markers / towers read
_TOKENS = {"<|image_pad|>": "image_token_id", "<|vision_start|>": "vision_start_token_id", "<|vision_end|>": "vision_end_token_id",
           "<|video_pad|>": "video_token_id", "<|content_image|>": "image_token_id"}
