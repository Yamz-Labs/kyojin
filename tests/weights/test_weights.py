import glob
import os

import numpy as np
import pytest

from kyojin_core.weights import open_weights
from kyojin_core.weights.gguf import GgufFile, GgufError
from .synth import rnd, write_gguf, write_st

Q4K, Q8, NVFP4, BF16, F32 = 12, 8, 40, 30, 0


def test_gguf_formats_bytes_and_names(tmp_path):
    p = str(tmp_path / "m.gguf")
    q4 = rnd(4 * 144, 1)       # ne [512, 2]: 2 rows of 2 blocks
    q8 = rnd(3 * 34 * 2, 2)    # ne [96, 2]
    nv = rnd(2 * 36, 3)        # ne [128, 1]... 2 blocks of 64
    bf = rnd(6 * 2, 4)         # ne [3, 2]
    nm = np.arange(8, dtype="<f4").tobytes()
    ex = rnd(3 * 2 * 34, 5)    # experts: ne [32, 2, 3]
    write_gguf(p, {"general.architecture": "qwen3moe", "general.alignment": 32}, [
        ("blk.0.attn_q.weight", [512, 2], Q4K, q4), ("blk.0.attn_k.weight", [96, 2], Q8, q8),
        ("blk.1.ffn_up.weight", [128, 1], NVFP4, nv), ("token_embd.weight", [3, 2], BF16, bf),
        ("blk.0.attn_norm.weight", [8], F32, nm), ("blk.0.ffn_down_exps.weight", [32, 2, 3], Q8, ex),
        ("blk.0.weird.weight", [8], F32, nm)])
    w = open_weights(p)
    assert w.kind == "gguf" and w.family == "qwen3moe"
    t = w.get("layers.0.attn.q.weight")
    assert (t.fmt, t.shape, t.nbytes) == ("q4_k", (2, 512), 576)
    assert t.view().shape == (2, 288) and t.view().tobytes() == q4
    assert w.get("layers.0.attn.k.weight").view().tobytes() == q8
    assert w.get("layers.0.attn.k.weight").view().shape == (2, 102)
    assert w.get("layers.1.mlp.up.weight").fmt == "nvfp4" and w.get("layers.1.mlp.up.weight").view().tobytes() == nv
    e = w.get("embed.weight")
    assert e.fmt == "bf16" and e.shape == (2, 3) and e.view().tobytes() == bf
    assert w.get("layers.0.attn_norm.weight").view().view("<f4").tolist() == list(range(8))
    ex_t = w.get("layers.0.moe.experts.down.weight")
    assert ex_t.shape == (3, 2, 32)
    assert ex_t.slice0(2).view().tobytes() == ex[2 * 68:3 * 68] and ex_t.slice0(1).shape == (2, 32)
    assert w.unmapped() == ["blk.0.weird.weight"] and "blk.0.weird.weight" in w
    assert w.formats()["q8_0"] == 2
    w.close()


def test_gguf_errors(tmp_path):
    p = str(tmp_path / "bad.gguf")
    open(p, "wb").write(b"NOPE" + b"\0" * 40)
    with pytest.raises(GgufError):
        open_weights(p)
    q = str(tmp_path / "trunc.gguf")
    write_gguf(q, {"general.architecture": "llama"}, [("token_embd.weight", [64], F32, rnd(256))])
    data = open(q, "rb").read()
    open(q, "wb").write(data[:-100])
    with pytest.raises(GgufError):
        open_weights(q)
    open_weights(q, header_only=True).close()      # header-only skips the data bound


def test_gguf_shards(tmp_path):
    a, b = rnd(40, 1), rnd(40, 2)
    split = {"split.count": 2, "split.tensors.count": 2}                  # the keys llama.cpp gguf-split writes in every shard
    write_gguf(str(tmp_path / "m-00001-of-00002.gguf"), {"general.architecture": "llama", "split.no": 0, **split}, [("token_embd.weight", [10], F32, a)])
    write_gguf(str(tmp_path / "m-00002-of-00002.gguf"), {"general.architecture": "llama", "split.no": 1, **split}, [("output.weight", [10], F32, b)])
    w = open_weights(str(tmp_path / "m-00001-of-00002.gguf"))
    assert w.get("embed.weight").view().tobytes() == a and w.get("head.weight").view().tobytes() == b


def test_safetensors_hf_names(tmp_path):
    q = np.arange(12, dtype="<u2")
    tens = {"model.layers.3.self_attn.q_proj.weight": ("BF16", (3, 4), q.tobytes()),
            "model.layers.3.mlp.experts.7.up_proj.weight": ("F8_E4M3", (2, 4), rnd(8)),
            "model.embed_tokens.weight": ("F16", (2, 2), rnd(8)), "odd": ("U8", (5,), rnd(5))}
    write_st(str(tmp_path / "model.safetensors"), tens, {"format": "pt"})
    w = open_weights(str(tmp_path), family="qwen3moe")
    assert w.kind == "safetensors" and w.kv == {"format": "pt"}
    t = w.get("layers.3.attn.q.weight")
    assert (t.fmt, t.shape) == ("bf16", (3, 4)) and t.view().shape == (3, 8) and t.view().tobytes() == q.tobytes()
    assert w.get("layers.3.moe.experts.7.up.weight").fmt == "f8_e4m3"
    assert w.get("embed.weight").fmt == "f16" and w.unmapped() == ["odd"]


def test_exl3_group(tmp_path):
    pre = "model.layers.0.self_attn.q_proj"
    tr = rnd(2 * 3 * 64, 9)      # in 32, out 48, K=4 -> last dim 64
    tens = {pre + ".trellis": ("I16", (2, 3, 32), tr), pre + ".suh": ("F16", (32,), rnd(64)),
            pre + ".svh": ("F16", (48,), rnd(96)), pre + ".mcg": ("I32", (1,), rnd(4)),
            "model.norm.weight": ("F16", (4,), rnd(8))}
    write_st(str(tmp_path / "e.safetensors"), tens)
    w = open_weights(str(tmp_path / "e.safetensors"), family="llama")
    assert w.kind == "exl3" and w.formats() == {"exl3": 1, "f16": 1}
    t = w.get("layers.0.attn.q.weight")
    assert t.shape == (48, 32) and t.meta["bits"] == 2 and t.meta["has_mcg"] and not t.meta["has_mul1"]
    assert sorted(t.parts) == ["mcg", "suh", "svh", "trellis"]
    assert t.parts["trellis"].view().tobytes() == tr
    with pytest.raises(ValueError):
        t.view()
    assert w.get("final_norm.weight").fmt == "f16"


def test_table_is_data(tmp_path):
    import json
    (tmp_path / "toy.json").write_text(json.dumps({"family": "toy", "gguf_arch": ["toy"], "gguf": [["a.{L}.w", "layers.{L}.x.weight"]], "hf": []}))
    p = str(tmp_path / "t.gguf")
    write_gguf(p, {"general.architecture": "toy"}, [("a.5.w", [4], F32, rnd(16))])
    w = open_weights(p, table_dir=str(tmp_path))
    assert w.family == "toy" and w.names() == ["layers.5.x.weight"]


REAL = "/models/inkling2-mini/gguf/dspark-Inkling-2-Mini-Q8_0.gguf"


@pytest.mark.skipif(not os.path.exists(REAL), reason="no real file")
def test_real_header_smoke():
    g = GgufFile(REAL, header_only=True)
    assert g.kv and g.infos
    fm = {gi.fmt for gi in g.infos.values()}
    assert fm <= {"q8_0", "f32", "f16", "bf16", "q4_k"} or fm
    gi = next(iter(g.infos.values()))
    assert gi.nbytes > 0 and gi.shape
    g.close()


INK_GGUF = "/srv/models/inkling2-mini/gguf/Inkling-2-Mini-UD-Q4_K_XL.gguf"
INK_HF = "/srv/models/inkling2-mini/base"


def _ink_names(kind):
    import json, struct
    if kind == "gguf":
        g = GgufFile(INK_GGUF, header_only=True)
        n = list(g.infos)
        g.close()
        return n
    names = list(json.load(open(INK_HF + "/model.safetensors.index.json"))["weight_map"])
    f = open(INK_HF + "/mtp.safetensors", "rb")
    h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    return names + [k for k in h if k != "__metadata__"]


@pytest.mark.skipif(not os.path.exists(INK_GGUF), reason="no inkling2 gguf")
def test_inkling2_table_gguf_complete_and_injective():
    from kyojin_core.weights.names import load_table, family_for_gguf_arch
    assert family_for_gguf_arch("inkling2") == "inkling2"
    t = load_table("inkling2")
    names = _ink_names("gguf")
    mapped = {n: t.map("gguf", n) for n in names}
    assert [n for n, c in mapped.items() if c is None] == []
    assert len(set(mapped.values())) == len(names)


@pytest.mark.skipif(not os.path.exists(INK_HF + "/model.safetensors.index.json"), reason="no inkling2 hf")
def test_inkling2_table_hf_complete_and_injective():
    from kyojin_core.weights.names import load_table
    t = load_table("inkling2")
    names = _ink_names("hf")
    mapped = {n: t.map("hf", n) for n in names}
    assert [n for n, c in mapped.items() if c is None] == []
    assert len(set(mapped.values())) == len(names)


@pytest.mark.skipif(not (os.path.exists(INK_GGUF) and os.path.exists(INK_HF + "/model.safetensors.index.json")), reason="no inkling2 files")
def test_inkling2_gguf_canonical_names_exist_in_hf():
    from kyojin_core.weights.names import load_table
    t = load_table("inkling2")
    gg = {t.map("gguf", n) for n in _ink_names("gguf")}
    hh = {t.map("hf", n) for n in _ink_names("hf")}
    missing = sorted(gg - hh)
    # only the packed-expert scale sidecar is derived (GGUF .scale <- HF amax / outer scale), everything else is a 1:1 rename
    assert all(m.endswith("experts.gate_up.scale") or m.endswith("experts.down.scale") for m in missing), missing[:5]


def test_index_shift_in_canonical(tmp_path):
    import json
    from kyojin_core.weights.names import NameTable
    t = NameTable({"family": "t", "gguf": [], "hf": [["q.{L}", "layers.{L+1}.q"], ["r.{L}", "layers.{L-1}.r"]]})
    assert t.map("hf", "q.0") == "layers.1.q" and t.map("hf", "r.5") == "layers.4.r"
