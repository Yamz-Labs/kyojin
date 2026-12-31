# SPDX-License-Identifier: MIT
"""Framework-neutrality checks for kyojin_core/graph/{ops,batch,mrope}.py:
- Zero direct `torch` or `mlx` imports anywhere (module-level or function-level AST scan).
- Clean import and pure-Python API usage when both `torch` and `mlx` are blocked.
- Core behavior preserved on MLX and/or PyTorch when installed."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NEUTRAL_FILES = (
    "kyojin_core/graph/ops.py",
    "kyojin_core/graph/batch.py",
    "kyojin_core/graph/mrope.py",
)
FORBIDDEN_ROOTS = frozenset({"torch", "mlx"})


def _backend_imports(rel_path: str) -> list[tuple[int, str]]:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel_path)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in FORBIDDEN_ROOTS:
                    hits.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                hits.append((node.lineno, node.module))
    return hits


@pytest.mark.parametrize("rel_path", NEUTRAL_FILES)
def test_zero_backend_imports_in_graph_files(rel_path: str):
    hits = _backend_imports(rel_path)
    assert hits == [], f"{rel_path} still imports backend modules: {hits}"


_NO_BACKEND_PROBE = """
import sys
for m in ("torch", "mlx", "mlx.core", "mlx.nn"):
    sys.modules[m] = None

from kyojin_core.graph import ops, batch, mrope


def _session_rows(x, lo, hi, N, r, n_sess):
    from kyojin_core.engine.decode_plan import row_kind, take_rows
    return take_rows(x, row_kind(x, N, n_sess), r, lo, hi)

assert mrope.section({"rope_parameters": {"mrope_section": [11, 11, 10], "mrope_interleaved": True}}) == ((11, 11, 10), True)
assert mrope.freq_axes((2, 1, 1), False, 4) == [0, 0, 1, 2]
assert mrope.rope_pos(None, {}) is None

assert _session_rows([10, 20, 30], 1, 2, 3, 1, 3) == 20
assert _session_rows(None, 0, 1, 2, 0, 2) is None
assert batch._cat_rows(["a", "b"]) == ["a", "b"]

try:
    ops.get_ops("unknown_fw")
    raise AssertionError("expected ValueError")
except ValueError:
    pass

print("OK")
"""


def test_graph_modules_import_without_torch_or_mlx():
    r = subprocess.run(
        [sys.executable, "-c", _NO_BACKEND_PROBE],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stderr[-2000:]


def _session_rows(x, lo, hi, N, r, n_sess):
    from kyojin_core.engine.decode_plan import row_kind, take_rows
    return take_rows(x, row_kind(x, N, n_sess), r, lo, hi)


def test_mlx_ops_and_batch_hooks():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.graph import batch, ops

    o = ops.get_ops("mlx")
    assert o.kind == "mlx"
    x = mx.array([[1.0, 2.0], [3.0, 4.0]])
    w = mx.ones((2,))
    y = o.rmsnorm(x, w, 1e-5)
    assert y.shape == (2, 2)
    assert _session_rows(x, 1, 2, 2, 1, 2).shape == (1, 2)
    stacked = batch._cat_rows([x[:1], x[1:]])
    assert isinstance(stacked, mx.array) and stacked.shape == (2, 2)


def test_torch_ops_batch_and_mrope_hooks():
    torch = pytest.importorskip("torch")
    from kyojin_core.graph import batch, mrope, ops

    o = ops.get_ops("torch")
    assert o.kind == "torch"
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    w = torch.ones(2)
    y = o.rmsnorm(x, w, 1e-5)
    assert y.shape == (2, 2)
    assert torch.equal(_session_rows(x, 1, 2, 2, 1, 2), x[1:2])
    assert torch.equal(batch._cat_rows([x[:1], x[1:]]), x)
    p = torch.arange(5)
    assert torch.equal(mrope.rope_pos(p.unsqueeze(0).expand(3, -1), {}), p)
