"""Golden rows for tests/vision/test_vit_cls_pairrope_hf.py: the transformers reference vision model of tests/vision/cls_vit_tiny.py
(vision_config.model_type inkling2_vision) on its seeded weights and test images -> tests/data/cls_vit_tiny_golden.npz.
Needs torch + a transformers with that model (CPU is enough); the test itself needs neither. Run from the repo root:
    python tools/gen_cls_vit_golden.py"""
import importlib.util
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("cls_vit_tiny", os.path.join(ROOT, "tests", "vision", "cls_vit_tiny.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

from transformers import AutoConfig, AutoModel  # noqa: E402

# pack key -> transformers key: the model's checkpoint renames (transformers conversion_mapping), applied in order
RENAMES = [(r"^model\.visual\.", ""), (r"^backbone\.embeddings\.position_embedding$", "embeddings.position_embedding.weight"),
           (r"^backbone\.embeddings\.", "embeddings."), (r"^backbone\.ln_pre\.", "pre_layernorm."), (r"^backbone\.layers\.", "layers."),
           (r"^proj_in\.", "merger.linear_1."), (r"^proj_out\.", "merger.linear_2."), (r"(layers\.\d+)\.ln_1\.", r"\1.layernorm_before."),
           (r"(layers\.\d+)\.ln_2\.", r"\1.layernorm_after."), (r"(layers\.\d+)\.mlp\.c_fc\.", r"\1.mlp.fc1."),
           (r"(layers\.\d+)\.mlp\.c_proj\.", r"\1.mlp.fc2."), (r"(layers\.\d+)\.ls_1\.gamma$", r"\1.lambda_1"),
           (r"(layers\.\d+)\.ls_2\.gamma$", r"\1.lambda_2")]


def hf_key(k: str) -> str:
    for a, b in RENAMES:
        k = re.sub(a, b, k)
    return k


def main(out=os.path.join(ROOT, "tests", "data", "cls_vit_tiny_golden.npz")):
    vc = {k: v for k, v in T.VC.items() if k != "model_type"}
    cfg = AutoConfig.for_model(T.VC["model_type"], **vc)
    cfg._attn_implementation = "eager"
    m = AutoModel.from_config(cfg).eval()
    sd = {hf_key(k): torch.from_numpy(v) for k, v in T.weights().items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    res = {}
    with torch.no_grad():
        for i, img in enumerate(T.images()):
            px, grid = T.hf_pixels(img)
            o = m(pixel_values=torch.from_numpy(px), image_grid_thw=torch.tensor([grid]))
            res[f"rows{i}"] = o.pooler_output.float().numpy()
            res[f"pixels{i}"] = px
        both = [T.hf_pixels(img) for img in T.images()]                # two images in one call: each keeps its own class row
        o = m(pixel_values=torch.from_numpy(np.concatenate([b[0] for b in both])), image_grid_thw=torch.tensor([b[1] for b in both]))
        res["rows_both"] = o.pooler_output.float().numpy()
    np.savez_compressed(out, **res)
    print(out, {k: v.shape for k, v in res.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])
