# SPDX-License-Identifier: MIT
"""Verify kyojin_core/kv/ is 100% backend-neutral (zero torch/mlx/triton imports)
and lazy-reexports Torch KV implementations from kyojin_core/backends/torch_kv/."""
from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_KV_DIR = _REPO_ROOT / "kyojin_core" / "kv"
_TORCH_KV_DIR = _REPO_ROOT / "kyojin_core" / "backends" / "torch_kv"
_BACKENDS_DIR = _REPO_ROOT / "kyojin_core" / "backends"
_FORBIDDEN_ROOTS = frozenset(("torch", "mlx", "triton"))

_SHIM_EXPORTS = (
    ("tq_torch", "tq_read"),
    ("qc_sparse", "sel_args"),
    ("qc_static", "write"),
)


def _iter_py_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*.py") if p.is_file())


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".", 1)[0])
    return roots


def test_kv_dir_has_zero_backend_imports():
    offenders: dict[str, set[str]] = {}
    for py in _iter_py_files(_KV_DIR):
        bad = _imported_roots(py) & _FORBIDDEN_ROOTS
        if bad:
            offenders[py.relative_to(_REPO_ROOT).as_posix()] = bad
    assert not offenders, f"backend imports found in kyojin_core/kv/: {offenders}"


def test_kv_modules_import_without_torch_mlx_triton(monkeypatch: pytest.MonkeyPatch):
    for mod_name in list(sys.modules):
        if mod_name in _FORBIDDEN_ROOTS or any(mod_name.startswith(f"{r}.") for r in _FORBIDDEN_ROOTS):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
        elif mod_name == "kyojin_core.kv" or mod_name.startswith("kyojin_core.kv."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
        elif mod_name == "kyojin_core.backends.torch_kv" or mod_name.startswith("kyojin_core.backends.torch_kv."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    for forbidden in _FORBIDDEN_ROOTS:
        monkeypatch.setitem(sys.modules, forbidden, None)

    for py in _iter_py_files(_KV_DIR):
        if py.name == "__init__.py":
            continue
        mod = importlib.import_module(f"kyojin_core.kv.{py.stem}")
        assert mod is not None

    # Pure-Python helpers stay directly usable without any accelerator library.
    live = importlib.import_module("kyojin_core.kv.live")
    assert live.page_ceil(257) == 512
    assert live.live_cap(100) == 256

    mla_q8 = importlib.import_module("kyojin_core.kv.mla_q8")
    assert mla_q8.n_groups(512, 64) == 9
    assert mla_q8.layout_ok(512, 64)
    assert mla_q8.is_q8({}) is False
    assert mla_q8.is_q8({"ks": 1, "k": object()}) is False

    kvwin = importlib.import_module("kyojin_core.kv.kvwin")
    assert kvwin.parse_spec("4:128").R == 4 + 128 + kvwin.MAX_DRAFT

    tq_torch = importlib.import_module("kyojin_core.kv.tq_torch")
    assert tq_torch.code_index(33, 4) == (4, 4, None, None)

    qc_static = importlib.import_module("kyojin_core.kv.qc_static")
    assert qc_static.kv_bytes_per_token(8, 128, 4, 4) > 0

    tq_static = importlib.import_module("kyojin_core.kv.tq_static")
    assert tq_static.margin() == 80


def test_kv_shims_lazy_reexport_and_unknown_attr():
    for stem, _ in _SHIM_EXPORTS:
        mod = importlib.import_module(f"kyojin_core.kv.{stem}")
        with pytest.raises(AttributeError):
            getattr(mod, "__nonexistent_kv_symbol__")

    torch = pytest.importorskip("torch")
    assert torch is not None
    for stem, attr in _SHIM_EXPORTS:
        shim = importlib.import_module(f"kyojin_core.kv.{stem}")
        impl = importlib.import_module(f"kyojin_core.backends.torch_kv.{stem}")
        assert getattr(shim, attr) is getattr(impl, attr)


def test_torch_kv_has_no_mlx_twin_top_level_defs():
    mlx_defs: set[str] = set()
    for py in sorted(_BACKENDS_DIR.glob("mlx*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                mlx_defs.add(node.name)

    collisions: dict[str, set[str]] = {}
    for py in _iter_py_files(_TORCH_KV_DIR):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        defs = {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
        }
        overlap = defs & mlx_defs
        if overlap:
            collisions[py.relative_to(_REPO_ROOT).as_posix()] = overlap
    assert not collisions, f"top-level function name collisions with MLX backends: {collisions}"
