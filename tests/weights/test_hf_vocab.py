"""The shared Hugging Face vocabulary: it agrees with every family table, and it never overrides one."""
import json
import os

import pytest

from kyojin_core.weights import hf_vocab as V
from kyojin_core.weights.names import NameTable, load_table

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
BEFORE = json.load(open(os.path.join(FIX, "hf_rules_before_vocab.json")))      # every table's "hf" rules before the vocabulary existed


def _fill(p):
    return p.replace("{L}", "3").replace("{E}", "17")


def _cases(rules):
    for r in rules:
        cond = r[2] if len(r) > 2 else {}
        yield _fill(r[0]), {_fill(cond["if"])} if "if" in cond else set()


@pytest.mark.parametrize("family", sorted(f for f, r in BEFORE.items() if r))
def test_a_table_keeps_its_meaning_with_the_vocabulary_behind_it(family):
    now = load_table(family)
    old = NameTable(dict(now.spec, hf=BEFORE[family], hf_vocab=False))
    on = NameTable(dict(now.spec, hf_vocab=True))
    for native, present in _cases(BEFORE[family]):
        want = old.map("hf", native, present)
        assert want is not None
        assert now.map("hf", native, present) == want
        assert on.map("hf", native, present) == want


@pytest.mark.parametrize("family", sorted(f for f, r in BEFORE.items() if r))
def test_shared_rules_can_leave_the_table(family):
    """a table without the rows the vocabulary already holds still maps every one of its names the same way"""
    spec = load_table(family).spec
    old = NameTable(dict(spec, hf=BEFORE[family], hf_vocab=False))
    slim = [r for r in BEFORE[family] if len(r) > 2 or V.lookup(r[0].replace("{L}", "3").replace("{E}", "17")) != _fill(r[1])]
    new = NameTable(dict(spec, hf=slim, hf_vocab=True))
    for native, present in _cases(BEFORE[family]):
        assert new.map("hf", native, present) == old.map("hf", native, present)


@pytest.mark.parametrize("wrapper", ("",) + V.WRAPPERS)
def test_wrappers_and_indices(wrapper):
    assert V.lookup(wrapper + "layers.12.self_attn.q_proj.weight") == "layers.12.attn.q.weight"
    assert V.lookup(wrapper + "layers.12.mlp.experts.511.down_proj.weight") == "layers.12.moe.experts.511.down.weight"
    assert V.lookup(wrapper + "embed_tokens.weight") == "embed.weight"


def test_unknown_and_nested_names_stay_unknown():
    for n in ("model.layers.1.self_attn.new_thing.weight", "model.draft_layers.1.input_layernorm.weight", "mtp.layers.0.input_layernorm.weight", "a.1.b.2.c.3"):
        assert V.lookup(n) is None


def test_opt_in_and_skip():
    n = "model.layers.0.self_attn.q_proj.weight"
    assert NameTable({"family": "x"}).map("hf", n) is None
    assert NameTable({"family": "x", "hf_vocab": True}).map("hf", n) == "layers.0.attn.q.weight"
    assert NameTable({"family": "x", "hf_vocab": True}).map("gguf", n) is None
    assert NameTable({"family": "x", "hf_vocab": True, "hf_vocab_skip": ["layers.{L}.self_attn.q_proj.weight"]}).map("hf", n) is None
    assert NameTable({"family": "x", "hf_vocab": True, "hf": [["model.layers.{L}.self_attn.q_proj.weight", "own.{L}"]]}).map("hf", n) == "own.0"


def test_split_rows_and_mul_ops():
    import numpy as np
    from kyojin_core.weights.derive import run_ops
    v = np.arange(4 * 7 * 3, dtype=np.float32).reshape(28, 3)                 # 4 heads, 5 key rows then 2 value rows each
    cfg = {"k": 5, "v": 2}
    k = run_ops([v], [["split_rows", "k+v"], ["slice", 1, 0, "k"], ["permute", 0, 2, 1]], cfg)
    assert k.shape == (4, 3, 5) and (k[2] == v[14:19].T).all()
    assert (run_ops([v], [["split_rows", "k+v"], ["slice", 1, "k", "k+v"]], cfg)[3] == v[26:28]).all()
    a, b, c, d = (np.full(2, x, np.float32) for x in (2, 3, 5, 7))
    assert run_ops([a, b, c, d], [["mul"], ["stack"]], {}).tolist() == [[10, 10], [21, 21]]
    with pytest.raises(ValueError):
        run_ops([v], [["split_rows", 5]], {})
    with pytest.raises(ValueError):
        run_ops([a, b, c], [["mul"]], {})


def test_hy4_hf_pack_opens_under_the_gguf_canonical_names(tmp_path):
    """fused MLA keys / values and per-head engram tensors of a Hugging Face Hy4 pack, through open_weights; the head count differs per layer"""
    import numpy as np
    from kyojin_core.weights import open_weights
    from .synth import write_st
    rng = np.random.default_rng(0)
    src, st = {}, {}

    def put(n, *shape):
        a = src[n] = rng.standard_normal(shape).astype(np.float32)
        st[n] = ("F32", shape, a.tobytes())
    for i, heads in enumerate((2, 4)):
        put(f"model.layers.{i}.self_attn.kv_b_proj.weight", heads * 7, 6)
        put(f"model.layers.{i}.self_attn.q_a_proj.weight", 4, 8)
    e = "model.layers.1.engram_layer."
    for i in range(4):
        put(e + f"key_projs.{i}.weight", 8, 5), put(e + f"key_projs.{i}.bias", 8)
        put(e + f"norm_query.{i}.weight", 8), put(e + f"norm_key.{i}.weight", 8), put(e + f"unified_per_hc_scales.{i}", 8)
    put(e + "value_proj.weight", 8, 5), put(e + "value_proj.bias", 8), put(e + "unified_pre_gamma", 8)
    for i in range(16):
        put(e + f"lookup_per_head_norms.{i}.weight", 3)
    write_st(str(tmp_path / "model.safetensors"), st)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "qk_nope_head_dim": 3, "v_head_dim": 4}))
    ws = open_weights(str(tmp_path), family="hy4")

    def val(n):
        t = ws.get(n)
        a = np.ascontiguousarray(t.view()).reshape(-1).view("<f4").reshape(t.shape)
        return a
    for i, heads in enumerate((2, 4)):
        kv = src[f"model.layers.{i}.self_attn.kv_b_proj.weight"].reshape(heads, 7, 6)
        assert (val(f"layers.{i}.attn.k_b.weight") == kv[:, :3].transpose(0, 2, 1)).all()
        assert (val(f"layers.{i}.attn.v_b.weight") == kv[:, 3:]).all()
        assert f"layers.{i}.attn.q_a.weight" in ws
    assert val("layers.1.engram.kv.weight").shape == (40, 5)
    assert (val("layers.1.engram.kv_b.weight")[4] == src[e + "value_proj.bias"]).all()
    assert (val("layers.1.engram.gate.weight")[2] == src[e + "norm_query.2.weight"] * src[e + "norm_key.2.weight"]).all()
    assert val("layers.1.engram.lookup_norm.weight").shape == (16, 3)
    assert "layers.1.engram.pre_gamma.weight" in ws
