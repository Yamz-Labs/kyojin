"""B3b: name tables of every served family. Fixtures = the real tensor names of each header (tests/weights/fixtures, made with header-only reads);
the real-file tests run when the model is on the machine (Mac ~/models, ~/work/ds41_gguf_headers; rocm-apu ~/models)."""
import glob
import json
import os

import pytest

from kyojin_core.weights import open_weights
from kyojin_core.weights.names import load_table, family_for_gguf_arch
from .synth import rnd, write_gguf, write_st

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
HOME = os.path.expanduser("~")
F8 = 43


def _fix(name):
    return json.load(open(os.path.join(FIX, name + ".json")))


@pytest.mark.parametrize("name", ["ds41_gguf", "ds41_hf", "hy4_gguf", "glm_exl3", "qwen_exl3"])
def test_fixture_every_tensor_maps_and_is_injective(name):
    fx = _fix(name)
    t = load_table(fx["family"])
    kind = "gguf" if fx["kind"] == "gguf" else "hf"
    mapped = {n: t.map(kind, n) for n in fx["names"]}
    assert [n for n, c in mapped.items() if c is None] == []
    assert len(set(mapped.values())) == len(mapped), "two native names share a canonical name"


def test_gguf_arch_registry():
    assert family_for_gguf_arch("deepseek41") == "ds41"
    assert family_for_gguf_arch("hy_v4_flash") == "hy4"
    assert family_for_gguf_arch("inkling2") == "inkling2"
    assert family_for_gguf_arch("deepseek2") == "deepseek2"


def test_ds41_gguf_and_hf_share_canonical_names():
    t = load_table("ds41")
    g = {t.map("gguf", n) for n in _fix("ds41_gguf")["names"]}
    h = {t.map("hf", n) for n in _fix("ds41_hf")["names"]}
    # every GGUF canonical name is an HF one, except the stacked experts (HF names them one by one) and the packed engram tensors
    gone = {c for c in g - h if ".moe.experts." not in c and not c.endswith("moe.router.bias_vl")}
    assert gone <= {"engram.table.weight", "layers.3.engram.gate.weight"}, gone


def test_mtp_and_indexer_names():
    t = load_table("ds41")
    assert t.map("hf", "mtp.1.ffn.experts.7.w2.scale") == "mtp.1.moe.experts.7.down.scale"
    assert t.map("hf", "layers.2.attn.indexer.wq_b.weight") == "layers.2.attn.indexer.q_b.weight"
    assert t.map("gguf", "blk.2.indexer.attn_q_b.weight") == "layers.2.attn.indexer.q_b.weight"
    h = load_table("hy4")
    assert h.map("gguf", "blk.42.nextn.eh_proj.weight") == "layers.42.mtp.eh_proj.weight"
    assert h.map("gguf", "blk.1.engram_kv_b.weight") == "layers.1.engram.kv_b.weight"
    assert h.map("gguf", "output_hc_fn.weight") == "head_hc.fn"


def test_f8_e4m3_b32_layout_detected_by_span(tmp_path):
    # plain: 64 elements = 64 bytes; B32: 2 blocks x 33 bytes. Same type id 43, the span to the next tensor decides.
    for tag, n_bytes, fmt in (("plain", 64, "f8_e4m3"), ("b32", 66, "f8_e4m3_b32")):
        p = str(tmp_path / f"{tag}.gguf")
        write_gguf(p, {"general.architecture": "x"}, [("a", [64], F8, rnd(n_bytes, 1)), ("b", [8], 0, rnd(32, 2))])
        w = open_weights(p)
        t = w.get("a")
        assert (t.fmt, t.nbytes) == (fmt, n_bytes)
        assert t.view().shape == (n_bytes,) and w.get("b").fmt == "f32"
        w.close()
    p = str(tmp_path / "last.gguf")      # last tensor: the span runs to the end of the file
    write_gguf(p, {"general.architecture": "x"}, [("b", [8], 0, rnd(32, 2)), ("a", [128], F8, rnd(132, 1))])
    t = open_weights(p).get("a")
    assert (t.fmt, t.nbytes, t.view().shape) == ("f8_e4m3_b32", 132, (132,))
    # rows: [rows, 64] B32 -> row_bytes 66
    p = str(tmp_path / "rows.gguf")
    write_gguf(p, {"general.architecture": "x"}, [("a", [64, 3], F8, rnd(198, 1)), ("b", [8], 0, rnd(32, 2))])
    t = open_weights(p).get("a")
    assert t.fmt == "f8_e4m3_b32" and t.shape == (3, 64) and t.view().shape == (3, 66)


def test_exl3_codebooks(tmp_path):
    def lin(pre, extra):
        d = {pre + ".trellis": ("I16", (2, 3, 32), rnd(2 * 3 * 64, 9)), pre + ".suh": ("F16", (32,), rnd(64)), pre + ".svh": ("F16", (48,), rnd(96))}
        d.update({pre + "." + k: ("I32", (), rnd(4)) for k in extra})
        return d
    tens = {}
    tens.update(lin("model.layers.0.mlp.gate_proj", []))
    tens.update(lin("model.layers.0.mlp.up_proj", ["mcg"]))
    tens.update(lin("model.layers.0.mlp.down_proj", ["mul1"]))
    write_st(str(tmp_path / "e.safetensors"), tens)
    w = open_weights(str(tmp_path / "e.safetensors"), family="llama")
    m = {n: w.get(n).meta for n in ("layers.0.mlp.gate.weight", "layers.0.mlp.up.weight", "layers.0.mlp.down.weight")}
    assert [m[k]["codebook"] for k in m] == ["3inst", "mcg", "mul1"]
    assert m["layers.0.mlp.gate.weight"]["codebook_mul"] == 89226354 and m["layers.0.mlp.gate.weight"]["codebook_add"] == 64248484
    assert m["layers.0.mlp.up.weight"]["codebook_mul"] == 0xCBAC1FED and m["layers.0.mlp.down.weight"]["codebook_mul"] == 0x83DCD12D
    tens.update({"model.layers.0.mlp.gate_proj.mcg": ("I32", (), rnd(4)), "model.layers.0.mlp.gate_proj.mul1": ("I32", (), rnd(4))})
    write_st(str(tmp_path / "bad.safetensors"), tens)
    with pytest.raises(ValueError):
        open_weights(str(tmp_path / "bad.safetensors"), family="llama")


def test_flint_and_mimo_loader_names():
    """No checkpoint on either machine: names from the rocm-apu exllamav3 architecture loaders (flint.py, mimo_v2.py)."""
    fl = load_table("flint")
    for n, c in [("model.layers.4.self_attn.softmax_offset", "layers.4.attn.sinks"), ("model.layers.4.self_attn.q_norm.weight", "layers.4.attn.q_norm.weight"),
                 ("model.layers.4.mlp.experts.9.up_proj.weight", "layers.4.moe.experts.9.up.weight"), ("model.layers.4.mlp.shared_expert.down_proj.weight", "layers.4.moe.shared.down.weight"),
                 ("model.layers.0.mlp.gate_proj.weight", "layers.0.mlp.gate.weight"), ("model.layers.4.mlp.gate.weight", "layers.4.moe.router.weight"), ("lm_head.weight", "head.weight")]:
        assert fl.map("hf", n) == c
    mi = load_table("mimo")
    for n, c in [("model.layers.4.self_attn.qkv_proj.weight", "layers.4.attn.qkv.weight"), ("model.layers.4.self_attn.qkv_proj.weight_scale_inv", "layers.4.attn.qkv.scale"),
                 ("model.layers.4.self_attn.attention_sink_bias", "layers.4.attn.sinks"), ("model.layers.4.mlp.gate.e_score_correction_bias", "layers.4.moe.router.bias"),
                 ("model.layers.4.mlp.experts.0.down_proj.weight_scale_inv", "layers.4.moe.experts.0.down.scale")]:
        assert mi.map("hf", n) == c


# ---- real files (skipped when absent) ----
def _real_gguf(path, family=None, header_only=True):
    if not os.path.exists(path):
        pytest.skip("no " + path)
    w = open_weights(path, family=family, header_only=header_only)
    assert w.unmapped() == []
    return w


def test_real_ds41_gguf_headers():
    p = HOME + "/work/ds41_gguf_headers/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf"
    w = _real_gguf(p)
    assert w.family == "ds41"
    t = w.get("engram.table.weight")
    assert t.fmt == "f8_e4m3_b32" and t.nbytes == t.shape[0] * t.shape[1] // 32 * 33      # shard 8 of the Mac header copy: B32
    assert w.get("layers.3.moe.experts.gate.weight").fmt == "mxfp4"


def test_real_hy4_gguf():
    p = HOME + "/models/hy4-flash-gguf/Hy4-flash-Q3_K-00001-of-00002.gguf"
    w = _real_gguf(p, header_only=False)
    assert w.family == "hy4" and w.get("engram.table.weight").fmt == "f8_e4m3"      # this pack is the plain layout


def _exl3_dir(tmp_path, src, pattern="model*.safetensors"):
    files = sorted(glob.glob(src + "/" + pattern))
    if not files:
        pytest.skip("no " + src)
    d = tmp_path / "set"
    d.mkdir()
    for f in files:
        os.symlink(f, str(d / os.path.basename(f)))
    return str(d)


def test_real_glm_exl3(tmp_path):
    w = open_weights(_exl3_dir(tmp_path, HOME + "/models/GLM-5.3-Flash-EXL3-Yamz", "model-*.safetensors"), family="glm")
    assert w.kind == "exl3" and w.unmapped() == []
    assert w.get("layers.3.moe.experts.5.gate.weight").meta["codebook"] in ("mul1", "mcg", "3inst")
    assert w.get("layers.0.kda.conv.weight").fmt == "bf16"


def test_real_qwen_exl3(tmp_path):
    w = open_weights(_exl3_dir(tmp_path, HOME + "/models/qwen38-27b-exl3-td-sc4.0", "model-*.safetensors"), family="qwen3_5")
    assert w.kind == "exl3" and w.unmapped() == []      # cal_trace.safetensors (calibration inputs) is not a model file: not opened
    assert w.get("head.weight").fmt == "exl3" and w.get("layers.0.gdn.qkv.weight").meta["codebook"] in ("mul1", "mcg", "3inst")


def test_real_glm_sidecars():
    p = HOME + "/models/GLM-5.3-Flash-EXL3-Yamz/mtp_eh_proj.st"
    if not os.path.exists(p):
        pytest.skip("no glm sidecar")
    for f, n in (("mtp_eh_proj.st", 1), ("draft2s.st", 6)):
        w = open_weights(HOME + "/models/GLM-5.3-Flash-EXL3-Yamz/" + f, family="glm")
        assert w.unmapped() == [] and len(w.names()) == n


def test_real_inkling2_dspark_draft_gguf():
    p = HOME + "/models/inkling2-mini/gguf/dspark-Inkling-2-Mini-Q8_0.gguf"
    w = _real_gguf(p)
    assert w.family == "dflash" and "draft.layers.0.attn.q.weight" in w and "draft.markov.w1.weight" in w
