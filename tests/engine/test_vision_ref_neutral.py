# SPDX-License-Identifier: MIT
"""AST guard: zero direct torch/mlx imports in ref/* and vision/*."""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]

NEUTRAL_FILES = (
    "kyojin_core/ref/exl3.py",
)


def _backend_imports(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in ("torch", "mlx"):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in ("torch", "mlx"):
                found.append(node.module)
    return found


def test_target_files_have_no_backend_imports():
    bad = {rel: _backend_imports(ROOT / rel) for rel in NEUTRAL_FILES}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"backend imports remain: {bad}"


def test_ref_and_vision_dirs_have_no_backend_imports():
    bad = {}
    for d in ("kyojin_core/ref", "kyojin_core/vision"):
        for p in sorted((ROOT / d).rglob("*.py")):
            hits = _backend_imports(p)
            if hits:
                bad[str(p.relative_to(ROOT))] = hits
    assert not bad, f"backend imports remain in ref/ or vision/: {bad}"
