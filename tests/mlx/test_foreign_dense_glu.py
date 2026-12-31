"""V1 kyojin-mac install_dense_glu on V2 (backends/mlx.py dense_mlp -> _foreign_glu -> vendored foreign_linear._glu_call): a gated MLP of stored linears
whose down projection has a one-launch GLU GEMV (fp8 / q8_0 class, <= GEMV8_ROWS rows) computes silu(gate) * up inside the down launch, like V1.
Golden: V2 dense_mlp output == V1 kyojin-mac 1.9.8 (kmlx-public) _glu_call over ITS OWN ForeignLinears of the same tensors, bitwise; and every case
V1 does not fuse (more rows, NVFP4 down, flag off, swiglu limit) runs the previous separate path, bitwise. Tiny shapes (the kernels are Metal kernels)."""
import json
import os
import sys
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402

H, F = 512, 256
P = "model.layers.0.mlp."
V1_ROOT = os.path.expanduser("~/work/kmlx-public")


def _fp8w(rs, shape):
    b = rs.randint(0, 256, size=shape).astype(np.uint8)
    b[(b & 0x7F) >= 0x50] = 0x30                                          # moderate magnitudes, no NaN codes
    return b.tobytes()


def _pack(tmp_path, down_fmt="fp8"):
    rs = np.random.RandomState(4)
    t = {}
    for nm, (n, k) in (("gate_proj", (F, H)), ("up_proj", (F, H)), ("down_proj", (H, F))):
        if nm == "down_proj" and down_fmt == "nvfp4":
            t[P + nm + ".weight"] = ("U8", (n, k // 2), rs.randint(0, 256, (n, k // 2)).astype(np.uint8).tobytes())
            t[P + nm + ".weight_scale"] = ("F8_E4M3", (n, k // 16), rs.randint(0x28, 0x40, (n, k // 16)).astype(np.uint8).tobytes())
            t[P + nm + ".weight_scale_2"] = ("F32", (1,), np.float32([0.003]).tobytes())
            continue
        t[P + nm + ".weight"] = ("F8_E4M3", (n, k), _fp8w(rs, (n, k)))
        t[P + nm + ".weight_scale"] = ("F32", (n, 1), rs.uniform(0.002, 0.01, (n, 1)).astype(np.float32).tobytes())
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "toy"}))
    return str(tmp_path)


def _mlp_graph():
    return types.SimpleNamespace(nodes=[types.SimpleNamespace(id="mlp", block="dense_mlp", ins=("x",), outs=("mlp",),
                                                              weights=dict(gate=P + "gate_proj.weight", up=P + "up_proj.weight", down=P + "down_proj.weight"))])


def _objs(path, fused):
    W = MlxPackWeights(path)
    if fused:
        W.plan_fusion(_mlp_graph())
    return W, [W(P + r + "_proj.weight") for r in ("gate", "up", "down")]


def _x(R):
    x16 = mx.array((np.random.RandomState(R).normal(0, 1, (R, H))).astype(np.float16))
    return x16, x16.astype(mx.float32)                                    # V2's residual stream is fp32; V1's model is fp16 (same values)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("KYOJIN_FP8STORED", "1")
    FL._FP8B_CACHE.clear()


def _count_glu(monkeypatch):
    n = [0]
    orig = FL.DevPack.apply_glu
    def wrap(self, *a, **k):
        n[0] += 1
        return orig(self, *a, **k)
    monkeypatch.setattr(FL.DevPack, "apply_glu", wrap)
    return n


def _stock(be, x, g, u, d):
    import mlx.nn as nn
    return be._linear(nn.silu(be._linear(x, g)) * be._linear(x, u), d)


@pytest.mark.parametrize("fused", [False, True], ids=["separate", "fused-gate-up"])
@pytest.mark.parametrize("R", [1, 2, 4, 8])
def test_dense_glu_runs_like_v1(tmp_path, monkeypatch, fused, R):
    path = _pack(tmp_path)
    W, (g, u, d) = _objs(path, fused)
    n = _count_glu(monkeypatch)
    x16, x32 = _x(R)
    y = np.asarray(MLXBackend().dense_mlp(x32, act="swiglu", gate=g, up=u, down=d))
    assert n[0] == 1                                                      # the one-launch GLU of the down projection ran
    assert np.array_equal(y, np.asarray(FL.dense_glu(x16, g, u, d)))     # same bits on fp16 input (V1's model dtype)
    if fused:
        assert isinstance(g, FL.GroupMember) and g._g is u._g


@pytest.mark.skipif(not os.path.isdir(os.path.join(V1_ROOT, "kyojin_mlx")), reason="no kyojin-mac 1.9.8 checkout")
@pytest.mark.parametrize("R", [1, 3, 8])
def test_dense_glu_equals_kyojin_mac_198(tmp_path, R):
    """V1 = kmlx-public (kyojin-mac 1.9.8): its own Packs (fp8stored per-channel branch of _read_safetensors), ForeignLinears, _glu_call"""
    path = _pack(tmp_path)
    _, (g, u, d) = _objs(path, False)
    sys.path.insert(0, V1_ROOT)
    try:
        import kyojin_mlx.foreign_linear as FL1
        import kyojin_mlx.foreign_pack as FP1
        import kyojin_mlx.vendor_input as VI1
    finally:
        sys.path.remove(V1_ROOT)
    ck = VI1.Checkpoint(path)
    lins = {}
    for r in ("gate", "up", "down"):
        c = VI1.classify_linear(ck.info(), P + r + "_proj")
        _, shp, w8 = ck.raw(c["weight"])
        sc = np.asarray(ck.scale_f32(c["scale"]), np.float32).reshape(-1)
        lins[r] = FL1.ForeignLinear(FP1.Pack("fp8", shp[0], shp[1], np.ascontiguousarray(w8).view(np.uint8), None, sc), None, mx.float16)
    m1 = types.SimpleNamespace(gate_proj=lins["gate"], up_proj=lins["up"], down_proj=lins["down"], _stock_call=None)
    x16, x32 = _x(R)
    y1 = np.asarray(FL1._glu_call(m1, x16))
    y2 = np.asarray(MLXBackend().dense_mlp(x32, act="swiglu", gate=g, up=u, down=d))
    assert np.array_equal(y1, y2)


@pytest.mark.parametrize("case", ["rows9", "rows64", "nvfp4_down", "flag_off", "limit"])
def test_cases_v1_does_not_fuse_keep_the_separate_path(tmp_path, monkeypatch, case):
    path = _pack(tmp_path, "nvfp4" if case == "nvfp4_down" else "fp8")
    _, (g, u, d) = _objs(path, False)
    if case == "flag_off":
        monkeypatch.setattr(FL, "DENSE_GLU", False)
    n = _count_glu(monkeypatch)
    R = {"rows9": 9, "rows64": 64}.get(case, 2)
    _, x32 = _x(R)
    be = MLXBackend()
    kw = dict(limit=7.0) if case == "limit" else {}
    y = np.asarray(be.dense_mlp(x32, act="swiglu", gate=g, up=u, down=d, **kw))
    assert n[0] == 0
    if case != "limit":
        assert np.array_equal(y, np.asarray(_stock(be, x32, g, u, d)))
