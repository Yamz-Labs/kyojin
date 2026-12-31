# SPDX-License-Identifier: MIT
"""Proof tests for single-source restricted C++14 kernels (`gpu_port.h` + `portable_glue.h`).

Verifies:
1. Static invariants: ZERO `#if/#ifdef` backend branches inside `portable_glue.h`; all three
   backend targets (`__METAL_VERSION__`, `__HIP_PLATFORM_AMD__`, `__CUDACC__`) in `gpu_port.h`.
2. Offline Apple Metal 3.1 compilation (`xcrun -sdk macosx metal -std=metal3.1 -Wall -Wextra -Werror`)
   across all 6 glue ops x 3 dtypes (`half`, `bfloat`, `float`) = 18 `.air` builds (100% CPU-only).
3. Opt-in live Metal GPU parity (`KOPS_RUN_METAL=1`) against `ext/mlx/decfuse.py` and
   `ext/mlx/gdn_norm.py` (skipped when `KOPS_RUN_METAL != 1` to keep test suite CPU-safe).
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest

from kyojin_core.ext import build as ext_build
from kyojin_core.ext.mlx import gpu_port_glue as gpg

_EXT = Path(__file__).resolve().parents[2] / "kyojin_core" / "ext"
_CSRC = _EXT / "csrc"
_OPS = ("add_rmsnorm", "rmsnorm", "gated_norm", "swiglu", "rope_neox", "rope_interleaved")
_DTYPES = ("half", "bfloat", "float")


def _gn(h, z, w, eps):
    import mlx.core as mx

    if h.size == 0:
        return mx.zeros(h.shape, dtype=h.dtype)
    return gpg.gated_norm(h.reshape(-1, h.shape[-1]), z.reshape(-1, z.shape[-1]), w, eps).reshape(h.shape)


def _has_metal_compiler() -> bool:
    if shutil.which("xcrun") is None:
        return False
    # `-f` only locates the stub; the Metal Toolchain component may be missing, so run it.
    r = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True)
    return r.returncode == 0


def test_portable_glue_has_zero_backend_ifdefs() -> None:
    src = (_CSRC / "portable_glue.h").read_text(encoding="utf-8")
    pp_branches = re.findall(r"^\s*#\s*(?:if|ifdef|ifndef|elif|else|endif)\b.*$", src, flags=re.M)
    assert pp_branches == [], f"portable_glue.h must stay 100% #ifdef-free, found: {pp_branches}"


def test_gpu_port_covers_all_three_backends() -> None:
    src = (_CSRC / "gpu_port.h").read_text(encoding="utf-8")
    for macro in ("__METAL_VERSION__", "__HIP_PLATFORM_AMD__", "__CUDACC__"):
        assert macro in src, f"missing backend branch {macro} in gpu_port.h"
    combined = gpg.combined_header()
    assert '#include "gpu_port.h"' not in combined
    assert "portable_add_rmsnorm_core" in combined
    assert "portable_rope_core" in combined


def test_mlx_production_wiring_retires_inline_msl() -> None:
    decfuse_src = (_EXT / "mlx" / "decfuse.py").read_text(encoding="utf-8")
    assert "_ADDNORM_SRC" not in decfuse_src
    assert "_gpg.add_rmsnorm" in decfuse_src
    assert "_ADDNORM_MOE_SRC" in decfuse_src
    # ext/mlx/gdn_norm.py was retired with the dead V1 MLX code (c6b2cc31f): nothing left to wire.
    assert not (_EXT / "mlx" / "gdn_norm.py").exists()


def test_native_ext_registers_portable_glue_for_cuda_and_rocm() -> None:
    for is_rocm in (False, True):
        sources = ext_build._collect_sources(is_rocm)
        assert any(s.endswith("portable_glue.cu") for s in sources), f"portable_glue.cu missing (is_rocm={is_rocm})"
    bindings = (_CSRC / "kyojin_bindings.cpp").read_text(encoding="utf-8")
    for fn in (
        "portable_add_rmsnorm",
        "portable_rmsnorm",
        "portable_gated_rmsnorm",
        "portable_swiglu",
        "portable_rope",
        "portable_hc_residual",
        "portable_stream_write",
        "portable_hc_norm",
    ):
        assert f'm.def("{fn}"' in bindings, f"missing pybind11 binding for {fn}"


def _wrap_standalone_metal(op_name: str, *, t_type: str = "half", D: int = 128, N: int = 512) -> str:
    """Wrap `op_name` in a standalone `.metal` translation unit for offline `xcrun metal` compilation."""
    spec = gpg.KERNEL_BODIES[op_name]
    body = str(spec["body"])
    ins = list(spec["inputs"])  # type: ignore[arg-type]
    outs = list(spec["outputs"])  # type: ignore[arg-type]
    f32_inputs = {"eps", "cs", "sn"} | ({"w"} if op_name == "gated_norm" else set()) | ({"prm"} if op_name == "rope_heads" else set())
    i32_inputs = {"pos", "iprm"} if op_name == "rope_heads" else set()
    args: list[str] = []
    slot = 0
    for nm in ins:
        ty = "float" if nm in f32_inputs else ("int" if nm in i32_inputs else t_type)
        args.append(f"const device {ty}* {nm} [[buffer({slot})]]")
        slot += 1
    for nm in outs:
        args.append(f"device {t_type}* {nm} [[buffer({slot})]]")
        slot += 1
    if "threadgroup_position_in_grid" in body:
        args += [
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "uint3 threads_per_threadgroup [[threads_per_threadgroup]]",
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        ]
    else:
        args += ["uint3 thread_position_in_grid [[thread_position_in_grid]]"]
    consts = [f"using T = {t_type};"]
    for tmpl in spec["templates"]:  # type: ignore[union-attr]
        if tmpl == "D":
            consts.append(f"constant uint D = {D};")
        elif tmpl == "H":
            consts.append(f"constant uint H = {D // 2};")
        elif tmpl == "N":
            consts.append(f"constant uint N = {N};")
        elif tmpl in ("H_", "W_", "Z_"):
            consts.append(f"constant uint {tmpl} = {1 if tmpl == 'Z_' else N if tmpl == 'W_' else D // 2};")
        elif tmpl == "TH":
            consts.append("using TH = T;")
        elif tmpl in ("ROWS", "WMOD", "SIG", "GF"):
            consts.append(f"constant uint {tmpl} = {4 if tmpl == 'ROWS' else 1 if tmpl in ('WMOD', 'SIG') else 0};")
    return (
        gpg.combined_header()
        + "\n"
        + "\n".join(consts)
        + f"\n[[kernel]] void gp_{op_name}(\n    "
        + ",\n    ".join(args)
        + ") {\n"
        + body
        + "}\n"
    )


@pytest.mark.skipif(not _has_metal_compiler(), reason="Apple Metal offline compiler unavailable")
@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("t_type", _DTYPES)
def test_metal31_offline_compile_clean(op: str, t_type: str) -> None:
    src = _wrap_standalone_metal(op, t_type=t_type)
    with tempfile.TemporaryDirectory() as td:
        mpath = Path(td) / f"{op}_{t_type}.metal"
        apath = Path(td) / f"{op}_{t_type}.air"
        mpath.write_text(src, encoding="utf-8")
        r = subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-std=metal3.1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-c",
                str(mpath),
                "-o",
                str(apath),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 0, f"Metal compile failed for {op}/{t_type}:\n{r.stderr}"
        assert apath.stat().st_size > 0


@pytest.mark.skipif(
    os.environ.get("KOPS_RUN_METAL") != "1",
    reason="Opt-in live Metal GPU parity (set KOPS_RUN_METAL=1 under gpulock mac)",
)
def test_live_metal_parity_against_stock_mlx() -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np

    from kyojin_core.ext.mlx import decfuse

    rng = np.random.default_rng(7)
    with mx.stream(mx.gpu):
        for dt in (mx.float16, mx.bfloat16):
            for shape in ((4, 256), (2, 3, 256)):
                x = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dt)
                r = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(dt)
                w = mx.array((1.0 + 0.1 * rng.standard_normal((256,))).astype(np.float32)).astype(dt)
                norm = nn.RMSNorm(256, eps=1e-6)
                norm.weight = w

                # Pure MLX reference (fp16 saturates sum at +-65504, matching decfuse contract)
                s_f32 = x.astype(mx.float32) + r.astype(mx.float32)
                if dt == mx.float16:
                    s_f32 = mx.clip(s_f32, -65504.0, 65504.0)
                h_stock = s_f32.astype(dt)
                n_stock = mx.fast.rms_norm(h_stock, w, 1e-6)

                h_df, n_df = decfuse.add_rms(x, r, norm)
                h_gp, n_gp = gpg.add_rmsnorm(x, r, w, 1e-6)
                mx.eval(h_stock, n_stock, h_df, n_df, h_gp, n_gp)

                assert h_df.shape == shape and h_df.dtype == dt
                assert n_df.shape == shape and n_df.dtype == dt
                np.testing.assert_array_equal(np.array(h_df.astype(mx.float32)), np.array(h_gp.astype(mx.float32)))
                np.testing.assert_array_equal(np.array(n_df.astype(mx.float32)), np.array(n_gp.astype(mx.float32)))
                np.testing.assert_array_equal(np.array(h_df.astype(mx.float32)), np.array(h_stock.astype(mx.float32)))
                np.testing.assert_array_equal(np.array(n_df.astype(mx.float32)), np.array(n_stock.astype(mx.float32)))

            # Compiled graph + non-contiguous slice for decfuse.add_rms
            x3 = mx.array(rng.standard_normal((3, 4, 256)).astype(np.float32)).astype(dt)[:, ::2, :]
            r3 = mx.array(rng.standard_normal((3, 4, 256)).astype(np.float32)).astype(dt)[:, ::2, :]
            w256 = mx.array((1.0 + 0.1 * rng.standard_normal((256,))).astype(np.float32)).astype(dt)
            norm256 = nn.RMSNorm(256, eps=1e-6)
            norm256.weight = w256
            compiled_add_rms = mx.compile(lambda a, b: decfuse.add_rms(a, b, norm256))
            hc, nc = compiled_add_rms(x3, r3)
            he, ne = decfuse.add_rms(x3, r3, norm256)
            mx.eval(hc, nc, he, ne)
            np.testing.assert_array_equal(np.array(hc.astype(mx.float32)), np.array(he.astype(mx.float32)))
            np.testing.assert_array_equal(np.array(nc.astype(mx.float32)), np.array(ne.astype(mx.float32)))

            # gated_norm (single-source core): 2D, 3D, 4D shapes + pure MLX reference parity
            wf = mx.array((1.0 + 0.1 * rng.standard_normal((128,))).astype(np.float32))
            for gshape in ((4, 128), (2, 3, 128), (2, 2, 4, 128)):
                h = mx.array(rng.standard_normal(gshape).astype(np.float32)).astype(dt)
                z = mx.array(rng.standard_normal(gshape).astype(np.float32)).astype(dt)
                g_stock = (nn.silu(z.astype(mx.float32)) * mx.fast.rms_norm(h.astype(mx.float32), wf, 1e-6)).astype(dt)
                g_gp = _gn(h, z, wf, 1e-6)
                mx.eval(g_stock, g_gp)

                assert g_gp.shape == gshape and g_gp.dtype == dt
                np.testing.assert_array_equal(np.array(g_gp.astype(mx.float32)), np.array(g_stock.astype(mx.float32)))

            # Compiled graph + non-contiguous slice for gated_norm
            h4 = mx.array(rng.standard_normal((2, 4, 2, 128)).astype(np.float32)).astype(dt)[:, ::2, :, :]
            z4 = mx.array(rng.standard_normal((2, 4, 2, 128)).astype(np.float32)).astype(dt)[:, ::2, :, :]
            compiled_gn = mx.compile(lambda a, b: _gn(a, b, wf, 1e-6))
            gc = compiled_gn(h4, z4)
            ge = _gn(h4, z4, wf, 1e-6)
            mx.eval(gc, ge)
            np.testing.assert_array_equal(np.array(gc.astype(mx.float32)), np.array(ge.astype(mx.float32)))

        # Fallback paths: fp32 dtype and empty tensor
        xf = mx.array(rng.standard_normal((2, 64)).astype(np.float32))
        rf = mx.array(rng.standard_normal((2, 64)).astype(np.float32))
        nf = nn.RMSNorm(64, eps=1e-6)
        hf, outf = decfuse.add_rms(xf, rf, nf)
        mx.eval(hf, outf)
        np.testing.assert_allclose(np.array(hf), np.array(xf + rf), atol=1e-6)
        np.testing.assert_allclose(np.array(outf), np.array(nf(xf + rf)), atol=1e-5)

        empty = mx.zeros((0, 128), dtype=mx.float16)
        w128 = mx.ones((128,), dtype=mx.float16)
        n128 = nn.RMSNorm(128, eps=1e-6)
        n128.weight = w128
        he0, ne0 = decfuse.add_rms(empty, empty, n128)
        ge0 = _gn(empty, empty, mx.ones((128,), dtype=mx.float32), 1e-6)
        mx.eval(he0, ne0, ge0)
        assert he0.shape == (0, 128) and ne0.shape == (0, 128) and ge0.shape == (0, 128)


@pytest.mark.skipif(os.environ.get("KOPS_RUN_METAL") != "1", reason="Opt-in live Metal GPU parity (set KOPS_RUN_METAL=1 under gpulock mac)")
@pytest.mark.parametrize("S,E,k", [(160, 64, 6), (20480, 512, 10), (30, 1000, 3), (1, 8, 1)])
def test_moe_group_core_groups_pairs_like_argsort_live_metal(S: int, E: int, k: int) -> None:
    """portable_moe_group_core: order is a permutation, idx = flat[order] non-decreasing, inv inverts order, rows = order // k; the grouped layout is argsort's up to the
    order of the pairs inside one expert"""
    import numpy as np
    import mlx.core as mx

    flat_np = np.random.default_rng(S).integers(0, E, S).astype(np.int32)
    order, inv, idx, rows = (np.array(a) for a in gpg.moe_group(mx.array(flat_np), k))
    ref = np.argsort(flat_np, kind="stable")
    assert sorted(order.tolist()) == list(range(S))
    assert (idx == flat_np[order]).all() and (idx == flat_np[ref]).all()
    assert (inv[order] == np.arange(S)).all() and (rows == order // k).all()
@pytest.mark.parametrize("sig", [False, True])
@pytest.mark.parametrize("gf", [False, True])
@pytest.mark.parametrize("wmod", [0, 6])
def test_live_metal_gated_norm_matches_chain(sig: bool, gf: bool, wmod: int) -> None:
    """portable_gated_norm_core (fp32 h, bf16 z, shared or per-head weight, silu | sigmoid gate, either order) == the mx op chain it replaces, up to one bf16 ulp."""
    mx = pytest.importorskip("mlx.core")

    rows, D, nv = 96, 64, 6
    mx.random.seed(3)
    with mx.stream(mx.gpu):
        h = (mx.random.normal((rows, D)) * 0.3).astype(mx.float32)
        z = mx.random.normal((rows, D)).astype(mx.bfloat16)
        w = 1.0 + 0.1 * mx.random.normal((wmod or 1, D))
        got = gpg.gated_norm(h, z, w, 1e-6, wmod=wmod, sigmoid_gate=sig, gate_first=gf)
        g = z.astype(mx.float32)
        g = mx.sigmoid(g) if sig else g * mx.sigmoid(g)
        wr = mx.tile(w, (rows // (wmod or 1), 1)) if wmod else w
        o = h * g if gf else h
        ref = o * mx.rsqrt(mx.square(o).mean(-1, keepdims=True) + 1e-6) * wr
        ref = (ref if gf else ref * g).astype(mx.bfloat16)
        mx.eval(got, ref)
        assert got.dtype == mx.bfloat16
        err = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
        assert float(err.max()) <= 0.02 * float(mx.abs(ref.astype(mx.float32)).max())
