# SPDX-License-Identifier: MIT
"""Tests for backend-neutral `kyojin_core.graph.block_math` and `kyojin_core.backends.common` factories."""
from __future__ import annotations

import ast
import math
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.backends import common as C
from kyojin_core.graph import block_math as BM
from kyojin_core.graph.ops import get_ops

ROOT = pathlib.Path(__file__).resolve().parents[2]
BANNED = frozenset({"torch", "mlx", "triton", "pycuda", "cupy", "Metal"})
BANNED_MODEL_NAMES = ("pixtral", "qwen", "deepseek", "mistral", "nemotron")


def _available_frameworks() -> list[str]:
    out = []
    for fw, mod in (("mlx", "mlx.core"), ("torch", "torch")):
        try:
            __import__(mod)
            out.append(fw)
        except Exception:
            pass
    return out


FRAMEWORKS = _available_frameworks()


def _imports_in(path: pathlib.Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imps: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                imps.add(a.name.split(".")[0])
        elif isinstance(n, ast.ImportFrom) and n.module:
            imps.add(n.module.split(".")[0])
    return imps


def test_ops_math_removed_and_block_math_neutral():
    assert not (ROOT / "kyojin_core/engine/ops_math.py").exists(), "kyojin_core/engine/ops_math.py must stay deleted"
    for rel in ("kyojin_core/graph/block_math.py", "kyojin_core/backends/common.py"):
        hits = _imports_in(ROOT / rel) & BANNED
        assert not hits, f"{rel} imported banned backend packages: {hits}"
    src = (ROOT / "kyojin_core/graph/block_math.py").read_text(encoding="utf-8").lower()
    model_hits = [m for m in BANNED_MODEL_NAMES if m in src]
    assert not model_hits, f"kyojin_core/graph/block_math.py contains banned model names: {model_hits}"


def _call_names(fn: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                names.add(f.attr)
    return names


def test_backend_rms_delegates_to_block_math():
    delegated = (
        ("kyojin_core/graph/shared_blocks.py", "_rms"),
        ("kyojin_core/backends/torch_mixers.py", "_rms"),
        ("tests/spec/dflash2_ref.py", "_rms"),
    )
    for rel, fn_name in delegated:
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        matches = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name]
        assert not matches, f"{rel} still defines private {fn_name}"
        calls = _call_names(tree)
        assert calls & {"rms_norm", "rms_weighted"}, f"{rel} must call block_math.rms_norm / rms_weighted"

    # mlx_mla_dsa._rms_norm is a fused Metal kernel wrapper (rms_cast / mx.fast.rms_norm), no manual RMS math
    mlx_rel = "kyojin_core/backends/mlx_mla_dsa.py"
    mlx_src = (ROOT / mlx_rel).read_text(encoding="utf-8")
    mlx_tree = ast.parse(mlx_src, filename=mlx_rel)
    mlx_fns = [n for n in ast.walk(mlx_tree) if isinstance(n, ast.FunctionDef) and n.name == "_rms_norm"]
    assert mlx_fns, f"{mlx_rel} missing _rms_norm"
    for fn in mlx_fns:
        calls = _call_names(fn)
        assert "rsqrt" not in calls, f"{mlx_rel}:_rms_norm must not duplicate manual rsqrt RMS math"
        assert "rms_norm_cast" in calls and "rms_norm" in calls

    # HyperStreamBlocks._hc_gates delegates to block_math.hc_gates
    ref_src = (ROOT / "kyojin_core/graph/hc_block.py").read_text(encoding="utf-8")
    ref_tree = ast.parse(ref_src, filename="hc_block.py")
    hc_fns = [n for n in ast.walk(ref_tree) if isinstance(n, ast.FunctionDef) and n.name == "_hc_gates"]
    assert hc_fns, "graph/hc_block.py missing _hc_gates"
    for fn in hc_fns:
        calls = _call_names(fn)
        assert "hc_gates" in calls and "sigmoid" not in calls


def test_backends_zero_twins_and_zero_dummy_ops_classes():
    backends_dir = ROOT / "kyojin_core" / "backends"
    mlx_funcs: dict[str, list[str]] = {}
    torch_funcs: dict[str, list[str]] = {}
    dummy_classes: list[str] = []
    for p in sorted(backends_dir.rglob("*.py")):
        rel = str(p.relative_to(ROOT))
        tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"), filename=str(p))
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and n.name.startswith("_Mlx") and n.name.endswith("Ops"):
                dummy_classes.append(f"{rel}:{n.name}")
        imps = _imports_in(p)
        is_m, is_t = "mlx" in imps, "torch" in imps
        if is_m and not is_t:
            for n in tree.body:
                if isinstance(n, ast.FunctionDef):
                    mlx_funcs.setdefault(n.name, []).append(rel)
        if is_t and not is_m:
            for n in tree.body:
                if isinstance(n, ast.FunctionDef):
                    torch_funcs.setdefault(n.name, []).append(rel)
    assert not dummy_classes, f"dummy wrapper classes found: {dummy_classes}"
    twins = sorted(set(mlx_funcs) & set(torch_funcs))
    assert not twins, f"MLX/torch top-level twin functions found: {twins}"


def test_common_flag_and_predicate_factories(monkeypatch):
    env_flag = C.make_env_flag("KYOJIN_TEST_FLAG_A")
    monkeypatch.delenv("KYOJIN_TEST_FLAG_A", raising=False)
    assert not env_flag()
    monkeypatch.setenv("KYOJIN_TEST_FLAG_A", "1")
    assert env_flag()
    monkeypatch.setenv("KYOJIN_TEST_FLAG_A", "0")
    assert not env_flag()

    exact_flag = C.make_env_flag("KYOJIN_TEST_FLAG_B", "0", exact="1")
    monkeypatch.setenv("KYOJIN_TEST_FLAG_B", "2")
    assert not exact_flag()
    monkeypatch.setenv("KYOJIN_TEST_FLAG_B", "1")
    assert exact_flag()

    assert C.make_const_flag(True)() is True
    assert C.make_const_flag(False)() is False
    assert C.make_flag_eq(lambda k: {"x": "1"}.get(k), "x", "1")() is True
    assert C.make_cap_flag(lambda: SimpleNamespace(ok=True), "ok")() is True
    assert C.make_device_cap_flag(lambda d: SimpleNamespace(tiled=(d == "gpu")), "tiled")("gpu") is True
    assert C.make_min_rows_flag(64)(64) is True
    assert C.make_min_rows_flag(64)(63) is False

    assert C.swa_comp_supported(64, 4, 8) is True
    assert C.swa_comp_supported(64, 9, 8) is False

    x = np.zeros((2, 16), dtype=np.float32)
    w = np.zeros((8, 4), dtype=np.float16)
    assert C.group_gemv_f32acc_supported(x, w, 4) is True
    assert C.group_gemv_f32acc_supported(x, w, 3) is False

    proj = C.make_project_out(key_fn=lambda y: 0, convert_r=lambda R, y: R, fused_fn=lambda y2, R, w: y2 * w, to_f32=None, cast_to=None)
    out = proj(np.ones((2, 3, 4), dtype=np.float32), 0, 2.0, {})
    assert out.shape == (2, 3, 4) and np.allclose(out, 2.0)

    pats = C.make_fused_patterns([("p1", ["a", "b"], lambda: 1)])
    assert pats() == [("p1", ("a", "b"), pats()[0][2])]


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_ops_math_rms_layer_gelu_activations(fw):
    ops = get_ops(fw)
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((4, 8)).astype(np.float32)
    w_np = (1.0 + 0.1 * rng.standard_normal((8,))).astype(np.float32)
    b_np = (0.05 * rng.standard_normal((8,))).astype(np.float32)
    x, w, b = ops.asarray(x_np), ops.asarray(w_np), ops.asarray(b_np)

    # Weighted RMSNorm
    y = ops.to_numpy(BM.rms_norm(ops, x, w, 1e-6))
    ref = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + 1e-6) * w_np
    np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-5)

    # Unweighted RMSNorm (outside_sqrt)
    y_out = ops.to_numpy(BM.rms_norm(ops, x, None, 1e-5, eps_mode="outside_sqrt"))
    ref_out = x_np / (np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True)) + 1e-5)
    np.testing.assert_allclose(y_out, ref_out, rtol=1e-5, atol=1e-5)

    # LayerNorm
    ln = ops.to_numpy(BM.layer_norm(ops, x, w, b, 1e-5))
    mu = x_np.mean(axis=-1, keepdims=True)
    var = ((x_np - mu) ** 2).mean(axis=-1, keepdims=True)
    ref_ln = (x_np - mu) / np.sqrt(var + 1e-5) * w_np + b_np
    np.testing.assert_allclose(ln, ref_ln, rtol=1e-5, atol=1e-5)

    # GELU exact, tanh, quick + vision_acts
    acts = BM.vision_acts(ops)
    g_exact = ops.to_numpy(acts["gelu_exact"](x))
    erf_vec = np.vectorize(math.erf)
    ref_exact = 0.5 * x_np * (1.0 + erf_vec(x_np / math.sqrt(2.0)))
    np.testing.assert_allclose(g_exact, ref_exact, rtol=1e-5, atol=1e-5)

    g_tanh = ops.to_numpy(acts["gelu_pytorch_tanh"](x))
    ref_tanh = 0.5 * x_np * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x_np + 0.044715 * x_np ** 3)))
    np.testing.assert_allclose(g_tanh, ref_tanh, rtol=1e-5, atol=1e-5)

    g_quick = ops.to_numpy(acts["quick_gelu"](x))
    ref_quick = x_np / (1.0 + np.exp(-1.702 * x_np))
    np.testing.assert_allclose(g_quick, ref_quick, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("fw", FRAMEWORKS)
def test_ops_math_gates_and_rotary(fw):
    ops = get_ops(fw)
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((3, 2, 8)).astype(np.float32)
    g_np = rng.standard_normal((3, 2, 8)).astype(np.float32)
    x, g = ops.asarray(x_np), ops.asarray(g_np)

    # sigmoid_gate + factory
    sg_fn = BM.make_sigmoid_gate(fw)
    sg = ops.to_numpy(sg_fn(x, g))
    ref_sg = x_np * (1.0 / (1.0 + np.exp(-g_np)))
    np.testing.assert_allclose(sg, ref_sg, rtol=1e-5, atol=1e-5)

    # relu2_clamp + factory
    r2_fn = BM.make_relu2_clamp(fw)
    r2 = ops.to_numpy(r2_fn(x, 4.0))
    ref_r2 = np.maximum(4.0 * np.tanh(x_np / 4.0), 0.0) ** 2
    np.testing.assert_allclose(r2, ref_r2, rtol=1e-5, atol=1e-5)

    # swiglu_clamped (pre and post)
    sw_pre = ops.to_numpy(BM.swiglu_clamped(ops, x, g, ops.silu, limit=0.5, mode="pre"))
    g_cl = np.minimum(x_np, 0.5)
    ref_pre = (g_cl / (1.0 + np.exp(-g_cl))) * np.clip(g_np, -0.5, 0.5)
    np.testing.assert_allclose(sw_pre, ref_pre, rtol=1e-5, atol=1e-5)

    # rot_neox, rot_pairs, rope_apply_pairs
    ang = rng.standard_normal((3, 1, 8)).astype(np.float32)
    c, s = ops.asarray(np.cos(ang)), ops.asarray(np.sin(ang))
    rn = ops.to_numpy(BM.rot_neox(ops, x, c, s))
    half = np.concatenate([-x_np[..., 4:], x_np[..., :4]], axis=-1)
    np.testing.assert_allclose(rn, x_np * np.cos(ang) + half * np.sin(ang), rtol=1e-5, atol=1e-5)

    ang2 = rng.standard_normal((3, 1, 4)).astype(np.float32)
    rp = ops.to_numpy(BM.rope_apply_pairs(ops, x, ops.asarray(np.cos(ang2)), ops.asarray(np.sin(ang2))))
    pairs = x_np.reshape(3, 2, 4, 2)
    ref_rp = np.stack([pairs[..., 0] * np.cos(ang2) - pairs[..., 1] * np.sin(ang2),
                       pairs[..., 0] * np.sin(ang2) + pairs[..., 1] * np.cos(ang2)], axis=-1).reshape(3, 2, 8)
    np.testing.assert_allclose(rp, ref_rp, rtol=1e-5, atol=1e-5)

    # hc_gates (both head=False and head=True)
    hc = 2
    xh_np = rng.standard_normal((3, hc, 4)).astype(np.float32)
    fn_np = rng.standard_normal((2 * hc, hc * 4)).astype(np.float32)
    base_np = rng.standard_normal((2 * hc,)).astype(np.float32)
    scale_np = np.array([0.5, 0.7], dtype=np.float32)
    pre, post = BM.hc_gates(
        ops, ops.asarray(xh_np), hc=hc, eps=1e-6, hc_eps=1e-4,
        fn=ops.asarray(fn_np), base=ops.asarray(base_np), scale=ops.asarray(scale_np), magnitude=2.0,
    )
    xf = xh_np.reshape(3, -1)
    xr = xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)
    mix = xr @ fn_np.T
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    np.testing.assert_allclose(ops.to_numpy(pre), sig(mix[:, :hc] * scale_np[0] + base_np[:hc]) + 1e-4, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(ops.to_numpy(post), 2.0 * sig(mix[:, hc:] * scale_np[1] + base_np[hc:]) + 1e-4, rtol=1e-3, atol=1e-3)
    pre_h, post_h = BM.hc_gates(
        ops, ops.asarray(xh_np), hc=hc, eps=1e-6, hc_eps=1e-4,
        fn=ops.asarray(fn_np[:hc]), base=ops.asarray(base_np[:hc]), scale=ops.asarray(scale_np), head=True,
    )
    assert post_h is None
    np.testing.assert_allclose(ops.to_numpy(pre_h), sig(mix[:, :hc] * scale_np[0] + base_np[:hc]) + 1e-4, rtol=1e-3, atol=1e-3)
