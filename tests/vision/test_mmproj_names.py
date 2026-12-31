# SPDX-License-Identifier: MIT
"""mmproj tensor-name rules (vision/mmproj.py): every tensor of a Qwen3-VL-style projector maps to the HF key the tower reads."""
import re

from kyojin_core.vision.mmproj import PROJECTORS


def _map(name):
    for p, t in PROJECTORS["qwen3vl_merger"][1]:
        m = re.fullmatch(p, name)
        if m:
            return t.format(*m.groups())


def test_names():
    assert _map("v.blk.7.attn_qkv.weight") == "blocks.7.attn.qkv.weight"
    assert _map("v.blk.0.ffn_down.bias") == "blocks.0.mlp.linear_fc2.bias"
    assert _map("v.blk.3.ln2.weight") == "blocks.3.norm2.weight"
    assert _map("v.patch_embd.weight") == "patch_embed.proj.weight"
    assert _map("v.position_embd.weight") == "pos_embed.weight"
    assert _map("mm.2.bias") == "merger.linear_fc2.bias"
    assert _map("v.post_ln.weight") == "merger.norm.weight"
    assert _map("v.deepstack.1.fc1.weight") == "deepstack_merger_list.1.linear_fc1.weight"
    assert _map("v.patch_embd.weight.1") is None            # the 2nd temporal slice is stacked into the first, not a key of its own
