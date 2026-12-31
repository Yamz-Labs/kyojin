"""Same-input linear fusion (weights/fuse_linear.py + MlxPackWeights.plan_fusion): groups come from the graph; each stored-kind partition binds as ONE
row-concatenated ForeignLinear seen through views. Gate: every fused member's output == its unfused linear, bitwise (CPU), whatever the call order."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.weights import fuse_linear as FU  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from tests.weights.synth import write_gguf, write_st  # noqa: E402

H = 512


def _node(i, block, ins, **w):
    return types.SimpleNamespace(id=i, block=block, ins=tuple(ins), outs=(i,), weights=dict(w))


def _graph(p):
    """attention q / k / v linears on one value, an MLP, a gdn block, and an o projection on another value (never fused)"""
    return types.SimpleNamespace(nodes=[
        _node("q", "linear", ["x"], weight=f"{p}q.weight"), _node("k", "linear", ["x"], weight=f"{p}k.weight"),
        _node("v", "linear", ["x"], weight=f"{p}v.weight"), _node("o", "linear", ["a"], weight=f"{p}o.weight"),
        _node("mlp", "dense_mlp", ["x2"], gate=f"{p}gate.weight", up=f"{p}up.weight", down=f"{p}down.weight"),
    ])


def _e4m3(rs, shape):
    return rs.randint(0x28, 0x48, size=shape).astype(np.uint8).tobytes()


def _fp8w(rs, shape):
    b = rs.randint(0, 256, size=shape).astype(np.uint8)
    b[(b & 0x7F) == 0x7F] = 0x30
    return b.tobytes()


def _f32(a):
    return np.asarray(a, np.float32).tobytes()


@pytest.fixture()
def st_pack(tmp_path, monkeypatch):
    monkeypatch.setenv("KYOJIN_FP8STORED", "1")
    rs = np.random.RandomState(3)
    t = {}
    P = "model.layers.0."
    for nm, n in (("self_attn.q_proj", 96), ("self_attn.k_proj", 32)):                          # fp8 per-channel / per-tensor: one fp8 partition
        t[P + nm + ".weight"] = ("F8_E4M3", (n, H), _fp8w(rs, (n, H)))
    t[P + "self_attn.q_proj.weight_scale"] = ("F32", (96, 1), _f32(rs.uniform(0.001, 0.01, (96, 1))))
    t[P + "self_attn.k_proj.weight_scale"] = ("F32", (1,), _f32([0.0042]))
    t[P + "self_attn.v_proj.weight"] = ("F32", (32, H), _f32(rs.normal(0, 0.02, (32, H))))     # dense: stays alone
    t[P + "self_attn.o_proj.weight"] = ("F8_E4M3", (H, 128), _fp8w(rs, (H, 128)))
    t[P + "self_attn.o_proj.weight_scale"] = ("F32", (1,), _f32([0.003]))
    for nm, gsc in (("mlp.gate_proj", 900.0), ("mlp.up_proj", 900.0), ("mlp.down_proj", 700.0)):  # compressed-tensors NVFP4, gate / up share the global scale
        k = H if nm != "mlp.down_proj" else 64
        n = 64 if nm != "mlp.down_proj" else H
        t[P + nm + ".weight_packed"] = ("U8", (n, k // 2), rs.randint(0, 256, (n, k // 2)).astype(np.uint8).tobytes())
        t[P + nm + ".weight_scale"] = ("F8_E4M3", (n, k // 16), _e4m3(rs, (n, k // 16)))
        t[P + nm + ".weight_global_scale"] = ("F32", (1,), _f32([gsc]))
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text('{"model_type": "toy"}')
    return str(tmp_path), "model.layers.0.self_attn.", "model.layers.0.mlp."


def _q8_0(rs, n, k):
    out = bytearray()
    for _ in range(n * k // 32):
        out += np.float16(rs.uniform(0.001, 0.02)).tobytes() + rs.randint(-127, 128, 32).astype(np.int8).tobytes()
    return bytes(out)


def _q4_k(rs, n, k):
    out = bytearray()
    for _ in range(n * k // 256):
        out += np.float16(rs.uniform(0.001, 0.01)).tobytes() + np.float16(rs.uniform(0.0, 0.005)).tobytes()
        out += rs.randint(0, 256, 12).astype(np.uint8).tobytes() + rs.randint(0, 256, 128).astype(np.uint8).tobytes()
    return bytes(out)


def _q6_k(rs, n, k):
    out = bytearray()
    for _ in range(n * k // 256):
        out += rs.randint(0, 256, 192).astype(np.uint8).tobytes() + rs.randint(-32, 32, 16).astype(np.int8).tobytes() + np.float16(rs.uniform(0.001, 0.01)).tobytes()
    return bytes(out)


@pytest.fixture()
def gguf_pack(tmp_path):
    rs = np.random.RandomState(4)
    ts = [("blk.0.attn_q.weight", [H, 128], 8, _q8_0(rs, 128, H)), ("blk.0.attn_k.weight", [H, 32], 8, _q8_0(rs, 32, H)),
          ("blk.0.attn_v.weight", [H, 32], 12, _q4_k(rs, 32, H)),                                  # other type: not merged with q / k
          ("blk.0.attn_output.weight", [H, H], 8, _q8_0(rs, H, H)),
          ("blk.0.ffn_gate.weight", [H, 64], 12, _q4_k(rs, 64, H)), ("blk.0.ffn_up.weight", [H, 64], 12, _q4_k(rs, 64, H)),
          ("blk.0.ffn_down.weight", [256, H], 12, _q4_k(rs, H, 256)),
          ("blk.1.ffn_gate.weight", [H, 64], 14, _q6_k(rs, 64, H)), ("blk.1.ffn_up.weight", [H, 64], 14, _q6_k(rs, 64, H))]   # K types: V1 never groups them
    p = str(tmp_path / "m.gguf")
    write_gguf(p, {"general.architecture": "llama"}, ts)
    return p


def _outs(W, names, xs, order):
    from kyojin_core.backends.mlx import MLXBackend
    be = MLXBackend()                                                         # the linear block the graph runs
    return {(n, i): np.asarray(be.linear(xs[i], weight=W(n)).astype(mx.float32)) for i in order for n in names}


def _check(path, g, names, monkeypatch, expect):
    mx.set_default_device(mx.cpu)
    rs = np.random.RandomState(0)
    xs = [mx.array(rs.normal(0, 1, (r, H)).astype(np.float16)) for r in (1, 7, 1)]
    W0 = MlxPackWeights(path)                                                 # never planned: every linear bound on its own
    ref = _outs(W0, names, xs, (0, 1, 2))
    FL._FP8B_CACHE.clear()
    W1 = MlxPackWeights(path)
    W1.plan_fusion(g)
    for n in names:
        W1(n)
    tags = {n: W1.bound[n] for n in names}
    assert {n: t.split("+")[-1].split("(")[0] for n, t in tags.items() if "+group" in t} == expect, tags
    for order in ((0, 1, 2), (2, 0, 1)):
        for perm in (names, names[::-1]):
            got = _outs(W1, perm, xs, order)
            for key, v in got.items():
                assert v.shape == ref[key].shape and np.array_equal(v, ref[key]), key
    return W1


def test_fusion_groups_come_from_the_graph():
    g = _graph("p.")
    assert FU.fusion_groups(g) == [["p.q.weight", "p.k.weight", "p.v.weight"], ["p.gate.weight", "p.up.weight"]]
    g.nodes.append(_node("other", "linear", ["y"], weight="p.k.weight"))           # a weight read elsewhere too stays whole
    assert FU.fusion_groups(g) == [["p.q.weight", "p.v.weight"], ["p.gate.weight", "p.up.weight"]]
    gdn = types.SimpleNamespace(nodes=[_node("g", "gdn", ["x"], qkv="a", z="b", a="c", b="d", conv="e", o="f")])
    assert FU.fusion_groups(gdn) == [["a", "b", "c", "d"]]


def test_safetensors_fp8_and_nvfp4_fused_outputs_equal_unfused_bitwise(st_pack, monkeypatch):
    path, pa, pm = st_pack
    g = types.SimpleNamespace(nodes=[_node(i, "linear", ["x"], weight=f"{pa}{i}_proj.weight") for i in "qkv"]
                              + [_node("o", "linear", ["a"], weight=f"{pa}o_proj.weight"),
                                 _node("mlp", "dense_mlp", ["x"], gate=f"{pm}gate_proj.weight", up=f"{pm}up_proj.weight", down=f"{pm}down_proj.weight")])
    names = [f"{pa}q_proj.weight", f"{pa}k_proj.weight", f"{pa}v_proj.weight", f"{pm}gate_proj.weight", f"{pm}up_proj.weight"]
    _check(path, g, names, monkeypatch, {f"{pa}q_proj.weight": "group2", f"{pa}k_proj.weight": "group2",
                                         f"{pm}gate_proj.weight": "group2", f"{pm}up_proj.weight": "group2"})


def test_gguf_same_type_members_fused_bitwise(gguf_pack, monkeypatch):
    W = MlxPackWeights(gguf_pack)
    names = ["layers.0.attn.q.weight", "layers.0.attn.k.weight", "layers.0.attn.v.weight", "layers.0.mlp.gate.weight", "layers.0.mlp.up.weight"]
    assert all(n in W for n in names)
    _check(gguf_pack, _graph("layers.0.attn.").__class__(nodes=[
        _node(i, "linear", ["x"], weight=f"layers.0.attn.{i}.weight") for i in "qkv"] + [
        _node("mlp", "dense_mlp", ["x2"], gate="layers.0.mlp.gate.weight", up="layers.0.mlp.up.weight", down="layers.0.mlp.down.weight")]),
        names, monkeypatch, {"layers.0.attn.q.weight": "group2", "layers.0.attn.k.weight": "group2",
                             "layers.0.mlp.gate.weight": "group2", "layers.0.mlp.up.weight": "group2"})


def test_group_keeps_no_output_once_every_member_took_it(gguf_pack, monkeypatch):
    """one product per input; once each member took its columns the group holds no activation (V1 GroupMember: weakref input, slices handed over once)"""
    mx.set_default_device(mx.cpu)
    W = MlxPackWeights(gguf_pack)
    W.plan_fusion(types.SimpleNamespace(nodes=[_node(i, "linear", ["x"], weight=f"layers.0.attn.{i}.weight") for i in "qk"]))
    q, k = W("layers.0.attn.q.weight"), W("layers.0.attn.k.weight")
    assert q._g is k._g
    x = mx.array(np.ones((2, H), np.float16))
    q(x), k(x)
    assert not q._g._park and q._g._x is None


def test_member_runs_alone_where_its_kernel_differs_from_the_group(gguf_pack, monkeypatch):
    """the V1 dispatch picks kernels by n * k: with the 8-bit wide threshold between the group (q | k, 160 x 512) and k (32 x 512), the group takes the
    wide product at 5..8 rows and k alone the GEMV; k must then serve itself alone there, and every row count stays bitwise its unfused linear"""
    from kyojin_core.ext.mlx import foreign_linear as FLm
    from kyojin_core.graph import stored_route as SR
    monkeypatch.setattr(SR, "WIDE8_MIN_SIZE", 128 * H)
    mx.set_default_device(mx.cpu)
    names = ["layers.0.attn.q.weight", "layers.0.attn.k.weight"]
    g = types.SimpleNamespace(nodes=[_node(i, "linear", ["x"], weight=f"layers.0.attn.{i}.weight") for i in "qk"])
    W0 = MlxPackWeights(gguf_pack)                                            # never planned: every linear bound on its own
    W1 = MlxPackWeights(gguf_pack)
    W1.plan_fusion(g)
    q, k = W1(names[0]), W1(names[1])
    assert "+group2" in W1.bound[names[0]] and "+group2(alone at" in W1.bound[names[1]]
    # the routing table now covers every row count up to 2048 (+ the big prefill sizes): both members also serve alone from the PI8 hook rows (1024+)
    small = frozenset(range(1, 1024))
    assert k._alone_rows & small == frozenset(range(5, 9)) and not (q._alone_rows & small)
    from kyojin_core.backends.mlx import MLXBackend
    be = MLXBackend()
    rs = np.random.RandomState(5)
    for R in (1, 4, 5, 6, 8, 9):
        x = mx.array(rs.normal(0, 1, (R, H)).astype(np.float16))
        for n in names[::-1]:
            a = np.asarray(be.linear(x, weight=W1(n)).astype(mx.float32))
            b = np.asarray(be.linear(x, weight=W0(n)).astype(mx.float32))
            assert np.array_equal(a, b), (n, R, float(np.max(np.abs(a - b))))


def test_k_formats_are_never_grouped(gguf_pack, monkeypatch):
    """V1 group_ok: the K / IQ block formats keep their own kernels (no grouped DevPack for them)"""
    W = MlxPackWeights(gguf_pack)
    W.plan_fusion(types.SimpleNamespace(nodes=[_node("m", "dense_mlp", ["x"], gate="layers.1.mlp.gate.weight", up="layers.1.mlp.up.weight")]))
    W("layers.1.mlp.gate.weight")
    assert W.bound["layers.1.mlp.gate.weight"] == "foreign-q6_k" and W.bound["layers.1.mlp.up.weight"] == "foreign-q6_k"
