# SPDX-License-Identifier: MIT
"""Wave U2-A regression guard: the 4 neutralized `kyojin_core/weights/` modules have zero
AST backend imports, import cleanly with `torch`/`mlx`/`triton`/`Metal` blocked, and
share no twin top-level function/class names across the new backend modules."""
from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NEUTRAL_FILES = (
    "kyojin_core/weights/pack_bind.py",
    "kyojin_core/weights/gguf_common.py",
    "kyojin_core/weights/hc_hybrid_exl3.py",
    "kyojin_core/weights/hc_hybrid_hf.py",
)
NEUTRAL_MODS = tuple(p[:-3].replace("/", ".") for p in NEUTRAL_FILES)
FORBIDDEN_ROOTS = frozenset({"torch", "mlx", "triton", "Metal"})


def _backend_imports(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_ROOTS:
                    hits.append(f"L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".", 1)[0]
            if root in FORBIDDEN_ROOTS:
                hits.append(f"L{node.lineno}: from {node.module} import ...")
    return hits


@pytest.mark.parametrize("rel_path", NEUTRAL_FILES)
def test_ast_zero_backend_imports(rel_path: str):
    hits = _backend_imports(REPO_ROOT / rel_path)
    assert hits == [], f"{rel_path} still imports backend modules: {hits}"


def test_subprocess_import_with_backends_blocked():
    script = f"""
import importlib
import sys

BLOCKED = {{"torch", "mlx", "triton", "Metal"}}

class _Blocker:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ModuleNotFoundError(f"blocked by test: {{fullname}}")
        return None

sys.meta_path.insert(0, _Blocker())
for mod_name in {NEUTRAL_MODS!r}:
    mod = importlib.import_module(mod_name)
    assert mod is not None
for loaded in list(sys.modules):
    assert loaded.split(".", 1)[0] not in BLOCKED, f"unexpectedly loaded {{loaded}}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_no_twin_top_level_defs_between_weight_backends():
    def _defs(rel: str) -> set[str]:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        return {
            n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }

    mlx_defs = _defs("kyojin_core/backends/mlx_pack_backend.py")
    torch_defs = _defs("kyojin_core/backends/torch_weights_backend.py")
    overlap = sorted(mlx_defs & torch_defs)
    assert overlap == [], f"twin top-level defs across mlx/torch weight backends: {overlap}"
