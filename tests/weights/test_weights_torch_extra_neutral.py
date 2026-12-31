# SPDX-License-Identifier: MIT
"""Neutrality checks for the 6 `kyojin_core/weights/` modules decoupled via
the torch backend:
- `nvfp4.py`
- `fastload.py`
- `exl3_rows.py`
- `params_json.py`
- `mxfp8.py`
- `fq4.py`
"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TARGETS = (
    ROOT / "kyojin_core" / "weights" / "nvfp4.py",
    ROOT / "kyojin_core" / "weights" / "fastload.py",
    ROOT / "kyojin_core" / "weights" / "exl3_rows.py",
    ROOT / "kyojin_core" / "weights" / "params_json.py",
    ROOT / "kyojin_core" / "weights" / "mxfp8.py",
    ROOT / "kyojin_core" / "weights" / "fq4.py",
)
FORBIDDEN_PREFIXES = ("torch", "mlx", "safetensors.torch")


def _backend_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == p or name.startswith(p + ".") for p in FORBIDDEN_PREFIXES):
                    hits.append((node.lineno, f"import {name}"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_PREFIXES):
                hits.append((node.lineno, f"from {mod} import ..."))
    return hits


@pytest.mark.parametrize("path", TARGETS, ids=lambda p: p.name)
def test_zero_backend_imports(path: Path):
    hits = _backend_imports(path)
    assert hits == [], f"Forbidden backend imports in {path}: {hits}"


def test_import_cleanly_without_torch_or_mlx():
    code = r"""
import sys
sys.modules["torch"] = None
sys.modules["mlx"] = None
sys.modules["safetensors.torch"] = None

import kyojin_core.weights.nvfp4 as nvfp4
import kyojin_core.weights.fastload as fastload
import kyojin_core.weights.exl3_rows as exl3_rows
import kyojin_core.weights.params_json as params_json
import kyojin_core.weights.mxfp8 as mxfp8
import kyojin_core.weights.fq4 as fq4

for name in (
    "composite", "dense_rows", "chunks",
    "modelopt_experts_spec", "modelopt_experts_arrays",
):
    assert hasattr(nvfp4, name), f"nvfp4 missing {name}"

for name in (
    "load_workers", "ensure_triton_cache", "is_cpu",
    "drop_cache", "MLX_READ_THREADS", "map_ordered",
):
    assert hasattr(fastload, name), f"fastload missing {name}"

for name in (
    "GROUP", "ring_bits",
):
    assert hasattr(exl3_rows, name), f"exl3_rows missing {name}"

for name in (
    "is_params_json_pack", "has_params_pack", "model_type_of",
    "read_params", "MxStack", "expert_stack_name", "bind_experts",
):
    assert hasattr(params_json, name), f"params_json missing {name}"

for name in ("dense_rows",):
    assert hasattr(mxfp8, name), f"mxfp8 missing {name}"

for name in ("GROUP", "has_fq4"):
    assert hasattr(fq4, name), f"fq4 missing {name}"

assert "torch" not in sys.modules or sys.modules["torch"] is None
assert "mlx" not in sys.modules or sys.modules["mlx"] is None
"""
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_pure_python_helpers_work_without_torch():
    from kyojin_core.weights import exl3_rows, fastload, fq4, params_json

    assert exl3_rows.ring_bits(97) == 6
    assert fastload.is_cpu("cpu") is True
    assert fastload.is_cpu("cuda") is False
    assert fastload.MLX_READ_THREADS == 8
    assert fq4.has_fq4({"a.weight_packed": 1, "a.weight_scale": 2, "a.weight_offset": 3}, "a") is True
    assert fq4.has_fq4({"a.weight_packed": 1}, "a") is False
    assert params_json.expert_stack_name("layers.3.experts.up.weight") == ("layers.3", "w1")
    assert params_json.expert_stack_name("layers.3.experts.down.weight") == ("layers.3", "w2")
    assert params_json.expert_stack_name("layers.3.attn.q.weight") is None
