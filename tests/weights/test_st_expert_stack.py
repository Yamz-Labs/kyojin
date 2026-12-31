"""Per-expert quantised safetensors experts (modelopt NVFP4 / W4A16_NVFP4 with CSF or plain scales, FP8 block; e.g. GLM-5.3-Flash-FP4-Local
`mlp.experts.{e}.{gate,up,down}_proj`) on the V2 generic MLX provider: the graph's stacked name `layers.L.moe.experts.<role>.weight` binds ONE
MlxStExpertStack (V1 DevPack of the per-expert V1 Packs) and moe_experts runs V1 ForeignSwitchGLU over the three roles.
Golden: V2 MoE output == V1 ForeignSwitchGLU over the V1 loader's Packs (bitwise) and == a float MoE on the V1 numpy decode (vendor_input.load_linear)."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.weights import vendor_input as VI  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights, MlxStExpertStack  # noqa: E402
from kyojin_core.weights.pack_descriptor import st_expert_names  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402
from tests.weights.test_csf_scales import _TAG, enc_csf32  # noqa: E402

E, H, F, TOPK = 4, 256, 128, 2
PRE = "model.language_model.layers.3.mlp.experts"


def _f32(a):
    return np.asarray(a, np.float32).tobytes()


def _nvfp4(t, rs, name, n, k, csf=False, w4a16=False):
    t[f"{name}.weight"] = ("U8", (n, k // 2), rs.randint(0, 256, (n, k // 2)).astype(np.uint8).tobytes())
    s = rs.randint(0x28, 0x40, (n, k // 16)).astype(np.uint8)
    s[rs.rand(n, k // 16) < 0.05] = 0x70
    if csf:
        for sx, a in enc_csf32(s).items():
            t[f"{name}.weight_scale.{sx}"] = (_TAG[a.dtype], a.shape, a.tobytes())
    else:
        t[f"{name}.weight_scale"] = ("F8_E4M3", (n, k // 16), s.tobytes())
    t[f"{name}.weight_scale_2"] = ("F32", (1,), _f32([rs.uniform(0.002, 0.004)]))
    if not w4a16:
        t[f"{name}.input_scale"] = ("F32", (1,), _f32([0.05]))


def _fp8b(t, rs, name, n, k):
    b = rs.randint(0, 256, (n, k)).astype(np.uint8)
    b[(b & 0x7F) >= 0x60] = 0x30                                          # moderate magnitudes, no NaN codes
    t[f"{name}.weight"] = ("F8_E4M3", (n, k), b.tobytes())
    t[f"{name}.weight_scale_inv"] = ("F32", (n // 128, k // 128), _f32(rs.uniform(0.001, 0.004, (n // 128, k // 128))))


def _pack(tmp_path, kind):
    rs = np.random.RandomState(3)
    t = {}
    for e in range(E):
        for role, (n, k) in (("gate_proj", (F, H)), ("up_proj", (F, H)), ("down_proj", (H, F))):
            name = f"{PRE}.{e}.{role}"
            if kind == "fp8_block":
                _fp8b(t, rs, name, n, k)
            else:
                _nvfp4(t, rs, name, n, k, csf=(kind == "nvfp4_csf"), w4a16=(kind == "w4a16_nvfp4"))
    write_st(str(tmp_path / "model.safetensors"), t)
    cfg = {"model_type": "toy"}
    if kind == "fp8_block":
        cfg["quantization_config"] = {"weight_block_size": [128, 128]}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


def _route():
    rs = np.random.RandomState(9)
    x = rs.normal(0, 1, (5, H)).astype(np.float16)
    sel = np.stack([rs.choice(E, TOPK, replace=False) for _ in range(5)]).astype(np.int32)
    w = rs.uniform(0.2, 1.0, (5, TOPK)).astype(np.float32)
    return x, sel, w


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("KYOJIN_FP8STORED", "1")
    mx.set_default_device(mx.cpu)
    FL._FP8B_CACHE.clear()


@pytest.mark.parametrize("kind", ["nvfp4", "nvfp4_csf", "w4a16_nvfp4", "fp8_block"])
def test_per_expert_st_experts_serve_as_one_switch(tmp_path, kind):
    path = _pack(tmp_path, kind)
    W = MlxPackWeights(path, family="glm")
    L = "layers.3.moe.experts"
    for r in ("gate", "up", "down"):
        assert f"{L}.{r}.weight" in W
    g, u, d = (W(f"{L}.{r}.weight") for r in ("gate", "up", "down"))
    assert all(isinstance(o, MlxStExpertStack) for o in (g, u, d))
    assert W.bound[f"{L}.down.weight"] == f"st-experts-{E}"
    x, sel, w = _route()
    y = np.asarray(MLXBackend()._moe_experts(mx.array(x), mx.array(sel), mx.array(w), act="swiglu", n_expert=E, gate=g, up=u, down=d).astype(mx.float32))

    ck = W._st_checkpoint() if kind == "nvfp4_csf" else VI.Checkpoint(path)   # V1 loader path on the same files (V1 reads no compressed scales)
    packs = {r: [FL.st_linear_pack(ck, VI.classify_linear(ck.info(), f"{PRE}.{e}.{r}_proj"), VI._config_block(ck.config), f"{PRE}.{e}.{r}_proj")
                 for e in range(E)] for r in ("gate", "up", "down")}
    for r, o in (("gate", g), ("up", u), ("down", d)):                     # per-expert Packs identical to V1's
        for a, b in zip(o.packs(), packs[r]):
            assert (a.fmt, a.n, a.k) == (b.fmt, b.n, b.k) and np.array_equal(np.asarray(a.qs), np.asarray(b.qs))
            assert np.array_equal(np.asarray(a.gscale, np.float32), np.asarray(b.gscale, np.float32))
            assert (a.meta is None) == (b.meta is None) and (a.meta is None or np.array_equal(np.asarray(a.meta), np.asarray(b.meta)))
    sw = FL.ForeignSwitchGLU(*(FL.DevPack(packs[r]) for r in ("gate", "up", "down")))
    y1 = sw(mx.array(x), mx.array(sel))
    y1 = np.asarray((y1.astype(mx.float32) * mx.array(w)[..., None]).sum(-2).astype(mx.float16).astype(mx.float32))
    assert np.array_equal(y, y1)                                           # bitwise == V1 ForeignSwitchGLU

    dec = {r: [VI.load_linear(ck, f"{PRE}.{e}.{r}_proj") for e in range(E)] for r in ("gate", "up", "down")}
    ref = np.zeros((5, H), np.float32)
    xf = x.astype(np.float32)
    for i in range(5):
        for j in range(TOPK):
            e = sel[i, j]
            a, b = dec["gate"][e] @ xf[i], dec["up"][e] @ xf[i]
            ref[i] += w[i, j] * (dec["down"][e] @ (a / (1 + np.exp(-a)) * b))
    rel = np.abs(y - ref).max() / np.abs(ref).max()
    assert rel < 3e-2, rel


def test_dense_or_mixed_experts_are_not_stacked(tmp_path):
    rs = np.random.RandomState(0)
    t = {}
    for e in range(2):
        for role, (n, k) in (("gate_proj", (F, H)), ("up_proj", (F, H)), ("down_proj", (H, F))):
            t[f"{PRE}.{e}.{role}.weight"] = ("F32", (n, k), rs.normal(0, 0.02, (n, k)).astype(np.float32).tobytes())
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "toy"}))
    W = MlxPackWeights(str(tmp_path), family="glm")
    assert st_expert_names(W.ws, "layers.3.moe.experts.gate.weight") is None                # dense per-expert tensors: not this binder


def test_clamped_swiglu_reaches_the_switch(tmp_path):
    """GLM-5.3 / DS4.1 swiglu limit: moe_experts act 'swiglu_clamp' builds the switch with that limit (== V1 ForeignSwitchGLU(limit=)), not the plain one"""
    path = _pack(tmp_path, "nvfp4")
    W = MlxPackWeights(path, family="glm")
    g, u, d = (W(f"layers.3.moe.experts.{r}.weight") for r in ("gate", "up", "down"))
    x, sel, w = _route()
    x = x * 8
    run = lambda **k: np.asarray(MLXBackend()._moe_experts(mx.array(x), mx.array(sel), mx.array(w), n_expert=E, gate=g, up=u, down=d, **k).astype(mx.float32))
    yc, yp = run(act="swiglu_clamp", clamp=0.5), run(act="swiglu")
    sw = FL.ForeignSwitchGLU(g._devpack(), u._devpack(), d._devpack(), limit=0.5)
    y1 = np.asarray((sw(mx.array(x), mx.array(sel)).astype(mx.float32) * mx.array(w)[..., None]).sum(-2).astype(mx.float16).astype(mx.float32))
    assert np.array_equal(yc, y1) and not np.allclose(yc, yp)


def test_st_expert_stacks_serve_after_release_source(tmp_path):
    """the serve path binds, then release_source() closes the pack: the per-expert stacks must already hold their packs (GLM-5.3 FP4: every
    request failed with 'no tensor layers.3.moe.experts.0.gate.weight ... (0 tensors)')"""
    path = _pack(tmp_path, "nvfp4_csf")
    x, sel, w = _route()

    def run(release):
        W = MlxPackWeights(path, family="glm")
        g, u, d = (W(f"layers.3.moe.experts.{r}.weight") for r in ("gate", "up", "down"))
        if release:
            W.release_source()
        return np.asarray(MLXBackend()._moe_experts(mx.array(x), mx.array(sel), mx.array(w), act="swiglu", n_expert=E, gate=g, up=u, down=d).astype(mx.float32))

    assert np.array_equal(run(True), run(False))
