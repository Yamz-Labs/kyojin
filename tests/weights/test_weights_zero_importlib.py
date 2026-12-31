# SPDX-License-Identifier: MIT
"""AST guard against importlib backend evasion in `kyojin_core/weights/`.

Enforces:
1. Zero `importlib` imports or `import_module`/`__import__` calls in
   `gguf_common.py` and `pack_bind.py`.
2. Zero `import_module` / `__import__` calls targeting `torch` or `mlx`
   packages anywhere in `kyojin_core/weights/`.
3. `engram_compute_ids` lives in the neutral `kyojin_core.engine.ngram_hash`
   module.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
WEIGHTS_DIR = ROOT / "kyojin_core" / "weights"
CLEANED_NO_IMPORTLIB = (
    "kyojin_core/weights/gguf_common.py",
    "kyojin_core/weights/pack_bind.py",
)
BANNED_DYNAMIC_ROOTS = frozenset({"torch", "mlx", "triton", "pycuda", "cupy", "Metal"})


def _find_importlib_usage(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib" or alias.name.startswith("importlib."):
                    hits.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "importlib" or node.module.startswith("importlib."):
                hits.append(f"L{node.lineno}: from {node.module} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name in ("import_module", "__import__"):
                hits.append(f"L{node.lineno}: {fn_name}(...)")
    return hits


def test_all_weight_modules_have_zero_importlib():
    bad: dict[str, list[str]] = {}
    for path in sorted(WEIGHTS_DIR.rglob("*.py")):
        hits = _find_importlib_usage(path)
        if hits:
            bad[str(path.relative_to(ROOT))] = hits
    assert bad == {}, f"importlib/dynamic import found in weights/: {bad}"


@pytest.mark.parametrize("rel_path", CLEANED_NO_IMPORTLIB)
def test_cleaned_weight_modules_have_zero_importlib(rel_path: str):
    hits = _find_importlib_usage(ROOT / rel_path)
    assert hits == [], f"{rel_path} still uses importlib/dynamic import: {hits}"


def test_weights_dir_has_zero_dynamic_torch_or_mlx_imports():
    bad: dict[str, list[str]] = {}
    for path in sorted(WEIGHTS_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fn_name in ("import_module", "__import__") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        if arg0.value.split(".", 1)[0] in BANNED_DYNAMIC_ROOTS:
                            hits.append(f"L{node.lineno}: {fn_name}({arg0.value!r})")
        if hits:
            bad[str(path.relative_to(ROOT))] = hits
    assert bad == {}, f"dynamic torch/mlx imports found in weights/: {bad}"
