#!/usr/bin/env python3
"""Generate kyojin_core/weights/tables/qwen3_5_moe.json: hf rules = the qwen3_5 ones with the dense MLP replaced by the MoE names (router, stacked experts in the
V1 / GGUF and mlx-lm switch_mlp spellings, shared expert + its sigmoid gate); gguf rules = the vendored V1 map (weights/ids/gguf_arch.ARCHS['qwen35moe'], llama.cpp
-> HF) composed with those hf rules (HF -> canonical), so the GGUF names cannot drift from the V1 loader. Value transforms are not names: see foreign_xform."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kyojin_core.weights.ids import gguf_arch as FN
from kyojin_core.weights.names import NameTable

R = os.path.join(ROOT, "kyojin_core", "weights", "tables") + os.sep
base = json.load(open(R + "qwen3_5.json"))
P = "model.language_model.layers.{L}."
moe_hf = [[P + "mlp.gate.weight", "layers.{L}.moe.router.weight"]]
for pj, cj in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
    moe_hf.append([P + f"mlp.switch_mlp.{pj}.weight", f"layers.{{L}}.moe.experts.{cj}.weight"])      # stacked experts (mlx-lm sanitized layout)
    moe_hf.append([P + f"mlp.experts.{pj}.weight", f"layers.{{L}}.moe.experts.{cj}.weight"])         # stacked experts (V1 foreign_names / GGUF ffn_*_exps)
for pj, cj in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
    moe_hf.append([P + f"mlp.shared_expert.{pj}.weight", f"layers.{{L}}.moe.shared.{cj}.weight"])
moe_hf.append([P + "mlp.shared_expert_gate.weight", "layers.{L}.moe.shared.gate_scalar.weight"])
hf = [r for r in base["hf"] if not re.match(r"model\.language_model\.layers\.\{L\}\.mlp\.(gate|up|down)_proj\.weight$", r[0])] + moe_hf
tab = NameTable({"family": "qwen3_5_moe", "hf": hf})
A = FN.ARCHS["qwen35moe"]
gg = []
for g, h in A.top.items():
    c = tab.map("hf", h.replace("model.", "model.language_model.", 1) if h.startswith("model.") else h)
    assert c, (g, h)
    gg.append([g, c])
kinds = [(k + ".weight", v + ".weight") for k, v in A.blk.items()] + list(A.exact.items())
for k, v in kinds:
    h = "model.language_model.layers.7." + v
    c = tab.map("hf", h)
    assert c, (k, h)
    gg.append(["blk.{L}." + k, c.replace("layers.7.", "layers.{L}.")])
out = {"family": "qwen3_5_moe", "gguf_arch": ["qwen35moe"], "gguf_via": "foreign", "gguf": gg, "hf": hf}   # gguf_via: names / config / transforms by the vendored V1 code (weights/gguf_foreign.py)
json.dump(out, open(R + "qwen3_5_moe.json", "w"), indent=1)
print(f"qwen3_5_moe.json: {len(hf)} hf rules, {len(gg)} gguf rules")
