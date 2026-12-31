# SPDX-License-Identifier: MIT
"""Unit tests for tools/tilelang_spike.py (CPU-only, no tilelang install required)."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import tilelang_spike as TS  # noqa: E402


def _fake_torch(backend: str) -> types.SimpleNamespace:
    if backend == "cuda":
        props = types.SimpleNamespace(name="RTX 3090", major=8, minor=6)
        cuda_api = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda idx: props,
            get_device_capability=lambda idx: (8, 6),
        )
        return types.SimpleNamespace(
            __version__="2.11.0+cu128",
            version=types.SimpleNamespace(cuda="12.8", hip=None),
            cuda=cuda_api,
        )
    if backend == "rocm":
        props = types.SimpleNamespace(name="AMD Radeon Graphics", gcnArchName="gfx1151:sramecc-:xnack-")
        cuda_api = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=lambda idx: props,
        )
        return types.SimpleNamespace(
            __version__="2.12.0a0+rocm7.13",
            version=types.SimpleNamespace(cuda=None, hip="7.2.4"),
            cuda=cuda_api,
        )
    raise ValueError(backend)


def test_probe_environment_backends():
    def mk_probe(modules: Dict[str, Any], versions: Dict[str, Optional[str]]):
        return TS.probe_environment(
            import_fn=lambda name: modules.get(name),
            version_fn=lambda name: versions.get(name),
        )

    # CUDA sm_86 without tilelang
    cuda_env = mk_probe(
        {"torch": _fake_torch("cuda")},
        {"torch": "2.11.0+cu128", "triton": "3.6.0"},
    )
    assert cuda_env["backend"] == "cuda"
    assert cuda_env["target_arch"] == "sm_86"
    assert cuda_env["target_in_matrix"] is True
    assert cuda_env["tilelang_available"] is False
    assert cuda_env["versions"]["tilelang"] is None

    # ROCm gfx1151 with tilelang mocked as present
    fake_tl = types.SimpleNamespace(__version__="0.1.10")
    rocm_env = mk_probe(
        {"torch": _fake_torch("rocm"), "tilelang": fake_tl},
        {"torch": "2.12.0a0+rocm7.13", "triton": "3.7.0", "tilelang": "0.1.10"},
    )
    assert rocm_env["backend"] == "rocm"
    assert rocm_env["target_arch"] == "gfx1151"
    assert rocm_env["target_in_matrix"] is True
    assert rocm_env["tilelang_available"] is True
    assert rocm_env["versions"]["tilelang"] == "0.1.10"

    # Apple MLX without torch or tilelang
    fake_mlx = types.SimpleNamespace(
        metal=types.SimpleNamespace(is_available=lambda: True),
        device_info=lambda: {"device_name": "Apple M5 Ultra", "architecture": "applegpu_g17d"},
    )
    mlx_env = mk_probe({"mlx.core": fake_mlx}, {"mlx": "0.32.4"})
    assert mlx_env["backend"] == "mlx"
    assert mlx_env["target_arch"] == "apple-metal"
    assert mlx_env["device_name"] == "Apple M5 Ultra"
    assert mlx_env["target_in_matrix"] is True
    assert mlx_env["tilelang_available"] is False

    # Pure CPU fallback
    cpu_env = mk_probe({}, {})
    assert cpu_env["backend"] == "cpu"
    assert cpu_env["target_arch"] is None
    assert cpu_env["target_in_matrix"] is False
    assert cpu_env["tilelang_available"] is False


def test_check_cli_json_schema_and_text(capsys):
    rc = TS.main(["--check", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)

    assert payload["schema_version"] == TS.SCHEMA_VERSION
    assert payload["mode"] == "check"
    assert "benchmarks" not in payload

    env = payload["environment"]
    assert env["backend"] in ("cuda", "rocm", "mlx", "cpu")
    assert isinstance(env["tilelang_available"], bool)
    for key in ("python", "tilelang", "tvm", "torch", "triton", "mlx"):
        assert key in env["versions"]
    matrix = env["target_matrix"]
    assert set(matrix.keys()) == {"sm_86", "gfx1151", "apple-metal"}
    for arch_meta in matrix.values():
        for field in ("backend", "matrix_unit", "maturity", "dense_fp16_gemm", "flash_prefill_fp16", "caveats"):
            assert field in arch_meta
    assert env["recommendation"]["v2_decision"] == "NO_SWAP"

    # Plain-text check mode also exits 0
    rc_txt = TS.main(["--check"])
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "Kyojin TileLang Feasibility Spike" in txt
    assert "sm_86" in txt and "gfx1151" in txt and "apple-metal" in txt


def test_bench_graceful_skip_when_tilelang_absent(monkeypatch, capsys):
    fake_env = TS.probe_environment(import_fn=lambda _: None, version_fn=lambda _: None)
    monkeypatch.setattr(TS, "probe_environment", lambda: fake_env)

    for mode in ("gemm", "flash", "all"):
        rc = TS.main(["--bench", mode, "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        bench = payload["benchmarks"]
        assert bench["mode"] == mode
        assert bench["status"] == "skipped"
        assert bench["tilelang_available"] is False
        assert "not installed" in bench["reason"]
        if mode in ("gemm", "all"):
            assert [r["shape"]["M"] for r in bench["gemm"]] == [1, 16, 128, 1024]
            assert all(r["shape"]["K"] == 4096 and r["shape"]["N"] == 4096 for r in bench["gemm"])
            assert all(r["status"] == "skipped" for r in bench["gemm"])
        else:
            assert "gemm" not in bench
        if mode in ("flash", "all"):
            sh = bench["flash_prefill"]["shape"]
            assert sh == {"B": 1, "H": 32, "T": 2048, "D": 128, "causal": True, "dtype": "float16"}
            assert bench["flash_prefill"]["status"] == "skipped"
        else:
            assert "flash_prefill" not in bench

    # Text output for skipped --bench all exits 0 cleanly
    rc_txt = TS.main(["--bench", "all"])
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "Benchmarks (mode=all, status=skipped):" in txt
    assert "FLASH B=1 H=32 T=2048 D=128 causal: skipped" in txt


def test_tile_config_flops_and_builder_guards(monkeypatch):
    # Tile configs pad skinny M cleanly and disable cp.async multi-stage off CUDA
    c1 = TS.gemm_tile_config(1, backend="cuda")
    assert c1["block_M"] == 16 and c1["M_padded"] == 16 and c1["num_stages"] == 2
    c16_rocm = TS.gemm_tile_config(16, backend="rocm")
    assert c16_rocm["block_M"] == 16 and c16_rocm["M_padded"] == 16 and c16_rocm["num_stages"] == 0
    c1024 = TS.gemm_tile_config(1024, backend="cuda")
    assert c1024["block_M"] == 128 and c1024["M_padded"] == 1024

    assert TS.gemm_flops(16, 4096, 4096) == 2 * 16 * 4096 * 4096
    assert TS.flash_prefill_flops(1, 32, 2048, 128, is_causal=True) == 2 * 1 * 32 * 2048 * 2048 * 128
    assert TS.flash_prefill_flops(1, 32, 2048, 128, is_causal=False) == 4 * 1 * 32 * 2048 * 2048 * 128

    # Guarded kernel builders fail clearly when tilelang is absent
    monkeypatch.setitem(sys.modules, "tilelang", None)
    with pytest.raises(RuntimeError, match="tilelang is not installed"):
        TS.build_tilelang_gemm_kernel(128, 4096, 4096)
    with pytest.raises(RuntimeError, match="tilelang is not installed"):
        TS.build_tilelang_flash_prefill_kernel(1, 32, 2048, 128)


def test_cli_subprocess_exit_codes():
    script = str(ROOT / "tools" / "tilelang_spike.py")
    p_check = subprocess.run([sys.executable, script, "--check", "--json"], capture_output=True, text=True, check=False)
    assert p_check.returncode == 0, p_check.stderr
    data = json.loads(p_check.stdout)
    assert data["schema_version"] == TS.SCHEMA_VERSION
    assert data["environment"]["backend"] in ("cuda", "rocm", "mlx", "cpu")

    p_default = subprocess.run([sys.executable, script], capture_output=True, text=True, check=False)
    assert p_default.returncode == 0, p_default.stderr
    assert "Decision:" in p_default.stdout

    p_bench = subprocess.run([sys.executable, script, "--bench", "all", "--json"], capture_output=True, text=True, check=False)
    assert p_bench.returncode == 0, p_bench.stderr
    bdata = json.loads(p_bench.stdout)
    assert "benchmarks" in bdata

    p_bad = subprocess.run([sys.executable, script, "--bench", "invalid"], capture_output=True, text=True, check=False)
    assert p_bad.returncode == 2
