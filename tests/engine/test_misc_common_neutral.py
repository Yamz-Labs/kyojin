# SPDX-License-Identifier: MIT
"""Backend-neutrality tests for the 9 decoupled common modules (Wave U1-B6).

Verifies:
  1. Zero `torch`, `mlx`, or `triton` import statements anywhere (including inside functions)
     in all 9 target modules.
  2. All 9 modules import cleanly and expose their framework-neutral APIs when `torch` and
     `mlx` are completely unavailable.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TARGET_FILES = [
    "kyojin_core/graph/sessions.py",
    "kyojin_core/add/wire.py",
    "kyojin_core/add/reference.py",
    "kyojin_core/tune/core.py",
    "kyojin_core/tune/tunableop.py",
    "kyojin_core/tune/dense_gemm.py",
    "kyojin_core/determinism.py",
    "kyojin_core/server/batch_vram.py",
    "kyojin_core/server/graph_engine.py",
]

TARGET_MODULES = [
    "kyojin_core.graph.sessions",
    "kyojin_core.add.wire",
    "kyojin_core.add.reference",
    "kyojin_core.tune.core",
    "kyojin_core.tune.tunableop",
    "kyojin_core.tune.dense_gemm",
    "kyojin_core.determinism",
    "kyojin_core.server.batch_vram",
    "kyojin_core.server.graph_engine",
]

FORBIDDEN_ROOTS = ("torch", "mlx", "triton")


def _backend_imports(path: str) -> list[tuple[int, str]]:
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_ROOTS:
                    hits.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root in FORBIDDEN_ROOTS:
                hits.append((node.lineno, f"from {mod} import ..."))
    return hits


@pytest.mark.parametrize("rel_path", TARGET_FILES)
def test_zero_backend_imports(rel_path: str):
    full = os.path.join(REPO_ROOT, rel_path)
    hits = _backend_imports(full)
    assert hits == [], f"{rel_path} still has backend imports: {hits}"


def test_clean_imports_without_torch_or_mlx():
    script = r"""
import importlib, sys

class _BlockBackend:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in ("torch", "mlx", "triton"):
            raise ModuleNotFoundError(f"blocked in neutrality test: {fullname}")
        return None

sys.meta_path.insert(0, _BlockBackend())

modules = [
    "kyojin_core.graph.sessions",
    "kyojin_core.add.wire",
    "kyojin_core.add.reference",
    "kyojin_core.tune.core",
    "kyojin_core.tune.tunableop",
    "kyojin_core.tune.dense_gemm",
    "kyojin_core.determinism",
    "kyojin_core.server.batch_vram",
    "kyojin_core.server.graph_engine",
]
for name in modules:
    mod = importlib.import_module(name)
    assert mod is not None, name

# Sanity-check neutral APIs without torch or mlx installed
import numpy as np
from kyojin_core import determinism
from kyojin_core.add import reference, wire
from kyojin_core.tune import core as tune_core, dense_gemm, tunableop
from kyojin_core.server import batch_vram, graph_engine
from kyojin_core.graph import sessions

assert isinstance(determinism.enabled(), bool)
arr = np.array([[[1.0, 2.0], [3.0, 4.0]]], dtype=np.float32)
np.testing.assert_allclose(determinism.slot_sum(arr), np.array([[4.0, 6.0]], dtype=np.float32))
assert reference.kld(np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]])) == 0.0
assert wire.flatten_config({"model_type": "x", "text_config": {"hidden_size": 16}})["hidden_size"] == 16
assert tune_core.CpuBackend().name == "cpu"
assert tunableop.runtime_validators() is None
assert dense_gemm.bucket(129) == 256
assert batch_vram.vram_begin() is None
assert graph_engine._alloc_bytes() is None
assert graph_engine._free_gb() is None
assert sessions.trim_alloc_cache() is False
assert "torch" not in sys.modules and "mlx" not in sys.modules
"""
    env = dict(os.environ, PYTHONPATH=REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"torch/mlx-free import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
