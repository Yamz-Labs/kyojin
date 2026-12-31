# SPDX-License-Identifier: MIT
"""AST ratchet audit across neutral kyojin_core packages.

Enforces:
1. Zero direct `torch`, `mlx`, `triton`, `pycuda`, `cupy`, or `Metal` imports
   (top-level or nested, including literal `import_module` / `__import__`).
2. Zero module-level `__getattr__` lazy dispatchers branching between MLX and
   torch backends.
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
NEUTRAL_DIRS = (
    "engine",
    "kv",
    "graph",
    "spec",
    "weights",
    "vision",
    "ref",
    "add",
    "tune",
)
BANNED_PACKAGES = frozenset({"torch", "mlx", "triton", "pycuda", "cupy", "Metal"})
NO_MODULE_GETATTR = (
    "kyojin_core/weights/gguf_common.py",
    "kyojin_core/weights/pack_bind.py",
    "kyojin_core/weights/hc_hybrid_exl3.py",
    "kyojin_core/weights/hc_hybrid_hf.py",
    "kyojin_core/graph/ops.py",
    "kyojin_core/tune/core.py",
)


def _neutral_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for name in NEUTRAL_DIRS:
        base = ROOT / "kyojin_core" / name
        assert base.is_dir(), f"missing neutral directory: {base}"
        files.extend(sorted(base.rglob("*.py")))
    return files


def _banned_imports(tree: ast.AST) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in BANNED_PACKAGES:
                    hits.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in BANNED_PACKAGES:
                hits.append(f"L{node.lineno}: from {node.module} import ...")
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name in ("import_module", "__import__") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.split(".")[0] in BANNED_PACKAGES:
                        hits.append(f"L{node.lineno}: {fn_name}({arg0.value!r})")
    return hits


def _is_dual_backend_getattr(node: ast.FunctionDef) -> bool:
    """True when a module-level `__getattr__` references both MLX and torch backends."""
    src_tokens: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            src_tokens.append(sub.value.lower())
        elif isinstance(sub, ast.Name):
            src_tokens.append(sub.id.lower())
        elif isinstance(sub, ast.Attribute):
            src_tokens.append(sub.attr.lower())
        elif isinstance(sub, ast.ImportFrom) and sub.module:
            src_tokens.append(sub.module.lower())
    joined = " ".join(src_tokens)
    has_mlx = "mlx" in joined
    has_torch = "torch" in joined
    return has_mlx and has_torch


def test_neutral_dirs_have_zero_banned_imports():
    bad: dict[str, list[str]] = {}
    for path in _neutral_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits = _banned_imports(tree)
        if hits:
            bad[str(path.relative_to(ROOT))] = hits
    assert not bad, f"banned backend imports found in neutral dirs: {bad}"


def test_neutral_dirs_have_zero_mlx_vs_torch_getattr():
    bad: list[str] = []
    for path in _neutral_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                if _is_dual_backend_getattr(node):
                    bad.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not bad, f"mlx-vs-torch __getattr__ dispatchers remain: {bad}"


def test_cleaned_modules_have_no_module_getattr():
    bad: list[str] = []
    for rel in NO_MODULE_GETATTR:
        path = ROOT / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "__getattr__":
                bad.append(f"{rel}:{node.lineno}")
    assert not bad, f"removed module-level __getattr__ reappeared: {bad}"


def test_weights_have_zero_importlib_backend_evasion():
    bad: dict[str, list[str]] = {}
    for path in sorted((ROOT / "kyojin_core" / "weights").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".", 1)[0] == "importlib":
                        hits.append(f"L{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".", 1)[0] == "importlib":
                    hits.append(f"L{node.lineno}: from {node.module} import ...")
            elif isinstance(node, ast.Call):
                fn = node.func
                fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fn_name in ("import_module", "__import__") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        if arg0.value.startswith("kyojin_core.backends"):
                            hits.append(f"L{node.lineno}: {fn_name}({arg0.value!r})")
        if hits:
            bad[str(path.relative_to(ROOT))] = hits
    assert not bad, f"importlib backend evasion found in kyojin_core/weights/: {bad}"
