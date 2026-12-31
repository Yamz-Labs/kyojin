"""A tower stored in a format its reader cannot decode is refused when the server starts, by the format's name: not at the first image, and
never read as if the packed bytes were values. Formats a reader does decode keep loading. Headers only, small tensors."""
import json
import types

import numpy as np
import pytest

pytest.importorskip("torch")
from kyojin_core import vision as V                                 # noqa: E402
from kyojin_core.vision import vit_common as VC                     # noqa: E402
from kyojin_core.vision.tables import require_readable             # noqa: E402
from kyojin_core.weights.safetensors import open_set                # noqa: E402
from tests.weights.foreign_synth import write_safetensors           # noqa: E402

Q = "vision_tower.layers.0.attn.q_proj"
ITEM = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}

MXFP4 = {".weight": ("U8", (32, 16)), ".weight_scale": ("F8_E4M3", (32, 1))}
EXL3 = {".trellis": ("U8", (4, 4)), ".suh": ("BF16", (4,)), ".svh": ("BF16", (4,))}
MXFP8_INV = {".weight": ("F8_E4M3", (32, 32)), ".weight_scale_inv": ("U8", (32, 1))}
MXFP8_OTHER = {".weight": ("F8_E4M3", (32, 32)), ".weight_scale": ("U8", (32, 1))}
NVFP4 = {".weight": ("U8", (32, 16)), ".weight_scale": ("F8_E4M3", (32, 2)), ".weight_scale_2": ("F32", ())}
FP8 = {".weight": ("F8_E4M3", (32, 32))}
DENSE = {".weight": ("BF16", (32, 32)), ".bias": ("BF16", (32,))}


def tensors(prefix, parts):
    return {prefix + s: (t, shape, np.zeros(int(np.prod(shape, dtype=int)) * ITEM[t], np.uint8)) for s, (t, shape) in parts.items()}


def pack(d, config, weights):
    (d / "config.json").write_text(json.dumps(config))
    write_safetensors(str(d / "model.safetensors"), weights)
    return str(d)


def window(d, parts):
    return pack(d, {"vision_config": {"model_type": "muse_glimmer_vision"}, "image_token_id": 7}, tensors(Q, parts))


def pixtral(d, parts):
    cfg = {"vision_config": {"model_type": "pixtral_mistral"}, "image_token_id": 7}
    w = tensors("vision_encoder.transformer.layers.0.attention.wq", parts)
    w.update(tensors("tok_embeddings", {".weight": ("U8", (8, 8)), ".weight_scale": ("F8_E4M3", (8, 1))}))    # the trunk's, not the tower's
    return pack(d, cfg, w)


def halfrope(d, parts):
    w = tensors("vision.blocks.0.attn.wqkv", parts)
    for k in ("vision.patch_embed.proj.weight", "aligner.w1.weight", "image_start", "image_newline", "image_end"):
        w.update(tensors(k, {"": ("BF16", (4, 4) if k.endswith("weight") else (4,))}))
    return pack(d, {"vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 1}, "hidden_size": 8, "image_token_id": 7}, w)


def start(path):
    """vision.wire as the server calls it -> (refusal text or None, log lines, family)"""
    engine, family, lines = types.SimpleNamespace(), types.SimpleNamespace(), []
    return V.wire(family, engine, path, "cpu", log=lines.append), lines, family


@pytest.mark.parametrize("build,parts,name", [
    (window, EXL3, "EXL3"), (window, MXFP4, "u8 with weight_scale"), (window, MXFP8_OTHER, "f8_e4m3 with weight_scale"), (window, FP8, "f8_e4m3"),
    (pixtral, EXL3, "EXL3"), (pixtral, MXFP8_INV, "f8_e4m3 with weight_scale_inv"), (pixtral, NVFP4, "NVFP4"), (pixtral, FP8, "f8_e4m3"),
    (halfrope, EXL3, "EXL3"), (halfrope, MXFP8_OTHER, "f8_e4m3 with weight_scale"), (halfrope, NVFP4, "NVFP4"), (halfrope, FP8, "f8_e4m3")])
def test_an_unreadable_tower_is_refused_at_start_by_name(tmp_path, build, parts, name):
    refusal, lines, family = start(build(tmp_path, parts))
    assert refusal and f"cannot read: {name} (" in refusal and not hasattr(family, "vision")
    assert [x for x in lines if "image input off" in x and name in x]


@pytest.mark.parametrize("parts", [DENSE, MXFP8_INV, NVFP4])
def test_the_window_tower_keeps_the_formats_it_decodes(tmp_path, parts):
    """the published Muse NVFP4 tower mixes all three"""
    infos, opened = open_set(window(tmp_path, parts))
    idx = VC.filter_vision_infos(infos)
    require_readable(idx, VC.window_reads)
    assert VC.decode_weight_bf16_np(idx, Q + ".weight").shape == (32, 32)
    del opened


@pytest.mark.parametrize("build", [pixtral, halfrope])
def test_a_dense_tower_passes_the_check(tmp_path, build):
    path = build(tmp_path, DENSE)
    try:
        V.tower_class(path, "cpu").from_pack(path, "cpu")
    except V.base.TowerFormatError:                                  # anything else: this pack is only a header, not a whole tower
        pytest.fail("a dense tower was refused")
    except Exception:  # noqa: BLE001
        pass
