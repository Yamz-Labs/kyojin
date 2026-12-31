"""Framework-neutrality contract for kyojin_core/spec/graph_spec.py."""
from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
GRAPH_SPEC = REPO / "kyojin_core" / "spec" / "graph_spec.py"
FORBIDDEN_TOP = {"torch", "mlx"}


def _backend_imports(path: pathlib.Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_TOP:
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in FORBIDDEN_TOP:
                hits.append((node.lineno, node.module))
    return hits


def test_graph_spec_zero_backend_imports():
    assert _backend_imports(GRAPH_SPEC) == [], f"Unexpected backend imports in {GRAPH_SPEC.name}"


def test_graph_spec_importable_without_torch_or_mlx():
    code = """
import sys
sys.modules["torch"] = None
sys.modules["mlx"] = None
sys.modules["mlx.core"] = None

from kyojin_core.spec import graph_spec as gs

assert hasattr(gs, "GraphSpec")
assert hasattr(gs, "PlainDecode")
assert hasattr(gs, "greedy_decoder")
assert gs.mark_points(None) == ()
assert gs.mark_points(7) == (7,)
assert gs.mark_points([12, 4, 12]) == (4, 12)
gs.prefill_big_done()
assert gs.spec_ctx_bound() == gs.SPEC_MAX_CTX
assert gs.slot_margin_gib(2) > gs.slot_margin_gib(1)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
