# SPDX-License-Identifier: MIT
"""Neutrality checks for:
- `kyojin_core/spec/heads/df2p_head.py`
- `kyojin_core/spec/heads/markov_rnn_head.py`
"""
from __future__ import annotations

import ast

from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TARGETS = (
    ROOT / "kyojin_core" / "spec" / "heads" / "df2p_head.py",
    ROOT / "kyojin_core" / "spec" / "heads" / "markov_rnn_head.py",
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

import kyojin_core.spec.heads.df2p_head as td
import kyojin_core.spec.heads.markov_rnn_head as mr

assert callable(mr.mtp_cfg)
assert callable(mr.mtp_file)
assert callable(mr.tap_names)
assert mr.mtp_cfg({"mtp_config": {"block_size": 8}}) is None

assert "torch" not in sys.modules or sys.modules["torch"] is None
assert "mlx" not in sys.modules or sys.modules["mlx"] is None
assert "kyojin_core.backends.torch_spec_heads" not in sys.modules
"""
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
