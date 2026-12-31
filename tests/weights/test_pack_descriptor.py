"""PackDescriptor: backend-neutral pack metadata, shared by graph_engine.load_pack and mlx_engine.load_meta (CPU only)."""
import json
import subprocess
import sys

import pytest

from kyojin_core.add import source, wire
from kyojin_core.weights.pack_descriptor import PackDescriptor


def _pack(tmp_path, cfg):
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "m.safetensors").write_bytes(b"")
    return str(tmp_path)


CFG = {"model_type": "llama", "hidden_size": 8, "num_hidden_layers": 2, "num_attention_heads": 2, "vocab_size": 16}


def test_neutral_no_torch_or_mlx():
    code = ("import sys; import kyojin_core.weights.pack_descriptor as m; "
            "bad=[k for k in sys.modules if k.split('.')[0] in ('torch','mlx')]; "
            "sys.exit(1 if bad else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
    desc = PackDescriptor.__module__
    assert desc == "kyojin_core.weights.pack_descriptor"


def test_parity_with_read_config(tmp_path):
    pack = _pack(tmp_path, CFG)
    d = PackDescriptor.from_path(pack)
    ref = source.read_config(pack, source.detect_format(pack))
    assert d.config == ref and d.format == ref["format"] == "safetensors" and d.model_type == "llama" and d.path == pack
    assert d.stop_meta() == wire.stop_meta(ref)
    assert d.graph_cfg() == wire.graph_config(ref)


def test_config_json_first_parity(tmp_path):
    pack = _pack(tmp_path, CFG)
    d = PackDescriptor.from_path(pack, config_json_first=True)
    assert d.config == {"model_type": "llama", "format": "safetensors", "raw": CFG, "path": pack}
    assert d.graph_cfg() == dict(wire.flatten_config(CFG), model_type="llama")
    assert d.stop_meta() is None


def test_missing_model_type(tmp_path):
    pack = _pack(tmp_path, {"hidden_size": 8})
    with pytest.raises(Exception):
        PackDescriptor.from_path(pack)


def test_raw_config_json_tolerant(tmp_path):
    pack = _pack(tmp_path, {"hidden_size": 8})                      # no model_type: still returned as is
    assert PackDescriptor.raw_config_json(pack) == {"hidden_size": 8}
    assert PackDescriptor.raw_config_json(str(tmp_path / "m.safetensors")) == {"hidden_size": 8}
    assert PackDescriptor.raw_config_json(str(tmp_path / "x" / "nope")) == {}
    (tmp_path / "config.json").write_text("{bad")
    assert PackDescriptor.raw_config_json(pack) == {}


def test_shared_format_tables():
    import numpy as np
    from kyojin_core.weights import formats
    assert all(f in formats.NP_DTYPE for f in formats.FLOAT_FORMATS + formats.INT_FORMATS)
    assert formats.NP_DTYPE["i64"] == np.dtype(np.int64) and formats.NP_DTYPE["u8"] == np.dtype(np.uint8)

    class T:
        loc, meta = None, {}
    t = T()
    assert not formats.is_materialized(t)
    t.meta = {"from_kv": 1}
    assert formats.is_materialized(t)
    t.loc, t.meta = 0, {}
    assert formats.is_materialized(t)


def test_extracted_planner_helpers():
    from types import SimpleNamespace
    from kyojin_core.weights import pack_descriptor as pd

    # validate_st_expert_packs
    pd.validate_st_expert_packs("l0", [SimpleNamespace(fmt="nvfp4", n=8, k=16), SimpleNamespace(fmt="nvfp4", n=8, k=16)])
    with pytest.raises(ValueError):
        pd.validate_st_expert_packs("l0", [SimpleNamespace(fmt="nvfp4", n=8, k=16), SimpleNamespace(fmt="fp8", n=8, k=16)])

    # all_source_names
    ws = SimpleNamespace(
        _m={"a.weight": SimpleNamespace(name="a.weight", native="model.a.weight"), "b.weight": SimpleNamespace(name="b.weight", native=None)},
        names=lambda: ["a.weight", "b.weight"],
        get=lambda n: ws._m[n],
    )
    assert pd.all_source_names(ws) == {"a.weight", "model.a.weight", "b.weight"}

    # moe_ahead_targets
    order = ["l0", "l1", "l2", "l3", "l4"]
    assert pd.moe_ahead_targets(order, "l0", {"l1"}, {"l2"}, 2) == []
    assert pd.moe_ahead_targets(order, "l0", set(), {"l1"}, 2) == ["l2"]
    assert pd.moe_ahead_targets(order, "l1", set(), set(), 2) == ["l2", "l3"]
    assert pd.moe_ahead_targets(order, "missing", set(), set(), 2) == []

    # dense_ahead_window
    ents = [("t0", [("f", 0, 10)]), ("t1", [("f", 10, 20)]), ("t2", [("f", 30, 30)])]
    idx = {"t0": 0, "t1": 1, "t2": 2}
    cum = [0, 10, 30]
    st = [0, 0]
    drop, pref = pd.dense_ahead_window(ents, idx, cum, st, "t0", 25)
    assert drop == [] and pref == [("f", 0, 10), ("f", 10, 20)] and st == [2, 0]
    drop2, pref2 = pd.dense_ahead_window(ents, idx, cum, st, "t2", 25)
    assert drop2 == [("f", 0, 10), ("f", 10, 20)] and pref2 == [("f", 30, 30)] and st == [3, 2]
    assert pd.dense_ahead_window(ents, idx, cum, st, "absent", 25) == ([], [])

    # plan_fused_group
    orig = pd.route_branch
    try:
        pd.route_branch = lambda FL, d, R, split=False: ("g",) if (split or d == "match" or R > 8) else ("m",)
        assert pd.plan_fused_group(None, "grp", ["miss", "miss2"], [4, 8]) is None
        alone, cuts = pd.plan_fused_group(None, "grp", ["match", "miss"], [4, 8])
        assert cuts == [0, 4, 12]
        assert alone[0] == frozenset()
        assert alone[1] == frozenset(range(1, 9))
    finally:
        pd.route_branch = orig


def test_linear_weight_names_keeps_the_projections_of_a_recurrent_block():
    from types import SimpleNamespace as N
    from kyojin_core.weights.pack_descriptor import linear_weight_names
    roles = ("qkv", "z", "a", "b", "conv", "norm", "o")
    lin, rec, other = linear_weight_names([N(block="gdn", weights={r: "g." + r for r in roles}), N(block="linear", weights={"weight": "l"}), N(block="rmsnorm", weights={"weight": "n"})])
    assert lin == {"l"} and rec == {"g.qkv", "g.z", "g.o"} and other == {"g.a", "g.b", "g.conv", "g.norm", "n"}


@pytest.mark.parametrize("layer", ["layers.3", "mtp.0", "mtp.layers.0"])
def test_experts_stored_one_by_one_are_found_in_trunk_and_draft_layers(layer):
    from types import SimpleNamespace
    from kyojin_core.weights import pack_descriptor as pd

    class Src(dict):
        kind = "exl3"

        def get(self, n):
            return self[n]

    pre = f"{layer}.moe.experts"
    ws = Src({f"{pre}.{e}.{r}.weight": SimpleNamespace(fmt="exl3", shape=(16, 16)) for e in range(2) for r in ("gate", "up", "down")})
    for r in ("gate", "up", "down"):
        assert pd.parse_moe_expert_role(f"{pre}.{r}.weight") == (pre, r)
        assert pd.exl3_expert_prefix(ws, f"{pre}.{r}.weight") == pre
        assert pd.stored_in_parts(ws, f"{pre}.{r}.weight")
    assert pd.exl3_expert_order(list(ws), lambda n: pd.exl3_expert_prefix(ws, n)) == [pre]
    assert pd.parse_moe_expert_role(f"x.{pre}.gate.weight") is None and pd.parse_moe_expert_role(f"{pre}.0.gate.weight") is None
