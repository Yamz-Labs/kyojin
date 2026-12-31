"""D1 (docs/GENERICITY_AUDIT.md): ERNIE-5.5 on the generic table path. The family resolver (weights/hc_hybrid_exl3.HcHybridExl3Weights, MLX) and
the generic binder (weights/pack_bind.MlxPackWeights + tables/ernie5_5_moe.json, its renames, conditional renames and derive ops) must bind
the same thing for every weight the graphs read: dense arrays bit for bit (dtype, shape, bytes), EXL3 linears with the same trellis /
suh / svh / codebook. CPU only (mx.cpu, a stub EXL3 factory: no Metal kernel). The routed experts are compared elsewhere (their two
binders differ by design today, see the D1 notes)."""
import re

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.graph.builders.hc_hybrid import build_block_draft, build_hc_hybrid  # noqa: E402
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.ernie55.hf_pack import write_pack  # noqa: E402

mx.set_default_device(mx.cpu)


class _Rec:
    """stub EXL3 kernel factory: records what it was built from"""
    def __init__(self, t, u, v, cb):
        self.t, self.u, self.v, self.cb = np.array(t), np.array(u), np.array(v), cb

    def __call__(self, x):
        raise AssertionError("no kernel call in a binding test")


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("ernie_hf"))
    return d, write_pack(d)


def _graph_names(c, monkeypatch):
    """canonical weight names the target graph + the DSpark graphs read (the table's names: DSpark stages mtp.{i}, experts moe.experts.*)"""
    from kyojin_core.graph.builders import hc_hybrid as B55
    monkeypatch.setattr(B55, "map_config", lambda c: None)          # the strict checks pin the 43-layer 4096-wide model (as tests/ernie55/test_sessions.py)
    names = set()
    for g in (build_hc_hybrid(dict(c)), *build_block_draft(dict(c))):
        for n in g.nodes:
            names.update(v for v in n.weights.values() if isinstance(v, str))
    return sorted(names)


def _bits(a):
    a = a if isinstance(a, mx.array) else mx.array(a)
    v = a.view(mx.uint16) if a.dtype in (mx.bfloat16, mx.float16) else a.view(mx.uint32) if a.dtype == mx.float32 else a
    return np.array(v)


def _same(name, old, new):
    if hasattr(old, "inner"):                                                   # Exl3MlxLinear on both sides
        new = getattr(new, "inner", None) if hasattr(new, "inner") else None
        assert new is not None, f"{name}: family path binds EXL3, generic path binds {type(new).__name__}"
        o, g = old.inner, new
        assert o.cb == g.cb, (name, o.cb, g.cb)
        for f in ("t", "u", "v"):
            a, b = getattr(o, f), getattr(g, f)
            assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8)), (name, f)
        return
    assert isinstance(new, mx.array), f"{name}: family path binds an array, generic path binds {type(new).__name__}"
    assert old.dtype == new.dtype, (name, old.dtype, new.dtype)
    assert tuple(old.shape) == tuple(new.shape), (name, old.shape, new.shape)
    assert np.array_equal(_bits(old), _bits(new)), f"{name}: values differ"


_FP8_O_GROUP = re.compile(r"\.attn\.o_a\.weight$")        # block-128 fp8 o_group: the family resolver keeps Fp8BlockWeight (FP8_BLOCK, bd613841d), the generic path widens to bf16


def test_generic_table_binds_what_the_family_resolver_binds(pack, monkeypatch):
    d, c = pack
    old = HcHybridExl3Weights(d, backend="mlx", linear=_Rec)
    new = MlxPackWeights(d, family="ernie5_5_moe", exl3_factory=_Rec)
    names = [n for n in _graph_names(c, monkeypatch) if ".moe.experts." not in n]
    assert any(n.startswith("mtp.") for n in names) and any(".moe.experts." in n for n in _graph_names(c, monkeypatch))
    assert len(names) > 100
    kinds = {"exl3": 0, "array": 0}
    for n in names:
        o, g = old(n), new(n)
        assert g is not None, f"{n}: the generic path has no {n}"
        if type(o).__name__ == "Fp8BlockWeight":                   # tracked by the xfail test below; every other name stays strict
            assert _FP8_O_GROUP.search(n), n
            continue
        _same(n, o, g)
        kinds["exl3" if hasattr(o, "inner") else "array"] += 1
    assert kinds["exl3"] > 20 and kinds["array"] > 60, kinds


@pytest.mark.xfail(strict=True, reason="CODE gap: MlxPackWeights widens the block-128 fp8 o_group to bf16 (2x the bytes); the family resolver keeps Fp8BlockWeight")
def test_generic_table_keeps_fp8_o_group_as_stored(pack, monkeypatch):
    d, c = pack
    old = HcHybridExl3Weights(d, backend="mlx", linear=_Rec)
    new = MlxPackWeights(d, family="ernie5_5_moe", exl3_factory=_Rec)
    names = [n for n in _graph_names(c, monkeypatch) if _FP8_O_GROUP.search(n)]
    assert names
    for n in names:
        assert type(new(n)).__name__ == type(old(n)).__name__ == "Fp8BlockWeight", n


def test_every_stored_tensor_is_named_or_consumed(pack):
    """nothing the graphs need stays under its file name: the only unmapped tensors are the derive sources and the scale grids"""
    d, c = pack
    ws = open_weights(d, family="ernie5_5_moe")
    left = [n for n in ws.unmapped() if not re.search(r"(mapping_proj\.weight|alpha_(pre|post|res)|gate\.weight(_1)?|softmax_offset|_scale_inv|"
                                                       r"linear_o_group_proj|kv_a_proj_with_mqa\.weight|kv_b_proj\.weight|hc_head_fn)$", n)]
    assert left == [], left[:10]


def test_one_native_name_two_meanings_by_layer_kind(pack):
    """o_proj after a grouped o_a (HCA) is attn.o_b, alone (MLA) attn.o: a conditional rule on the layer's other tensors"""
    d, c = pack
    ws = open_weights(d, family="ernie5_5_moe")
    ratios = c["compress_ratios"]
    for i, r in enumerate(ratios):
        want, other = ("attn.o", "attn.o_b") if r == -2 else ("attn.o_b", "attn.o")
        assert f"layers.{i}.{want}.weight" in ws.names() and f"layers.{i}.{other}.weight" not in ws.names(), i
    assert "mtp.0.attn.o_b.weight" in ws.names() and "mtp.0.attn.o_a.weight" in ws.names()


def test_derive_rounds_to_nearest_even_and_refuses_a_partial_source_set(tmp_path):
    from kyojin_core.weights import derive as D
    a = np.array([1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, -(1.0 + 2 ** -8), 3.0], np.float32)          # ties: to even (down, up), sign kept, exact
    assert np.array_equal(D.to_bf16_bits(a), np.array(mx.array(a).astype(mx.bfloat16).view(mx.uint16)))
    rule = [{"name": "x.{L}", "from": ["a.{L}.w", "a.{L}.s"], "ops": [["fp8_block"]]}]
    from kyojin_core.weights.tensor import Tensor
    t = Tensor("a.0.w", "a.0.w", "u8", (4, 4), 16, lambda: np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError, match=r"a\.0\.s"):
        D.derived(rule, {"a.0.w": t}, {})


def test_every_graph_weight_name_exists_in_the_generic_binder(pack, monkeypatch):
    """the builder's names are the table's: target, DSpark stages (mtp.{i}) and the routed experts (moe.experts.{gate,up,down}.weight)"""
    d, c = pack
    new = MlxPackWeights(d, family="ernie5_5_moe", exl3_factory=_Rec)
    names = _graph_names(c, monkeypatch)
    missing = [n for n in names if n not in new]
    assert missing == [], missing[:10]
    assert {n.rsplit(".", 2)[-2] for n in names if ".moe.experts." in n} == {"gate", "up", "down"}


def test_legacy_name_maps_the_generic_names_to_the_family_resolver():
    from kyojin_core.weights.hc_hybrid_hf import legacy_name
    assert legacy_name("mtp.2.attn.kv.weight", 43) == "layers.45.attn.kv.weight"
    assert [legacy_name(f"layers.3.moe.experts.{p}.weight", 43) for p in ("gate", "up", "down")] == ["layers.3.moe.w1", "layers.3.moe.w3", "layers.3.moe.w2"]
    assert legacy_name("mtp.0.moe.experts.down.weight", 43) == "layers.43.moe.w2"
    for n in ("layers.7.attn.k_b", "dspark.markov_w1", "head_hc.fn", "layers.3.moe.router"):
        assert legacy_name(n, 43) == n


def test_family_resolver_binds_the_exl3_experts_under_the_generic_names(pack):
    """the old path keeps serving the builder's new expert names: the same packed EXL3 experts object as moe.w1 / w3 / w2 (not the mxfp4 fallback)"""
    d, c = pack
    old = HcHybridExl3Weights(d, backend="mlx", linear=_Rec)
    from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts
    for L in ("layers.1", "mtp.0"):
        ex = [old(f"{L}.moe.experts.{p}.weight") for p in ("gate", "up", "down")]
        assert isinstance(ex[0], Exl3MlxExperts) and ex[0] is ex[1] is ex[2], (L, type(ex[0]).__name__)
    assert old("layers.1.moe.experts.gate.weight") is old("layers.1.moe.w1")
