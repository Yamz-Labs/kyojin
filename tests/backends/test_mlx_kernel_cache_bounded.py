# SPDX-License-Identifier: MIT
"""The kernel cache of ext/mlx stays bounded: a launcher called again reuses its kernel (builds are counted, nothing runs on the GPU)."""
import ast
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")


def test_router_select_builds_its_kernel_once(monkeypatch):
    from kyojin_core.ext.mlx import fuse, kernels

    built = []
    monkeypatch.setattr(kernels, "_cache", {})
    monkeypatch.setattr(mx.fast, "metal_kernel", lambda **kw: built.append(kw["name"]) or (lambda **_: (None, None)))
    lg, bias = mx.zeros((4, 8)), mx.zeros((8,))
    for _ in range(3):
        fuse.router_select(lg, bias, 2, True, 1.0)
    assert built == ["kyojin_router_select0"] and len(kernels._cache) == 1


def test_no_content_key_holds_a_lambda():
    """_kern(None, ...) keys on (name, source, header): a lambda there is a new key on every call"""
    root = Path(__file__).resolve().parents[2] / "kyojin_core"
    bad = [f"{p.name}:{n.lineno}" for p in root.rglob("*.py") for n in ast.walk(ast.parse(p.read_text()))
           if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) == "_kern"
           and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value is None
           and any(isinstance(a, ast.Lambda) for a in [*n.args[1:], *(k.value for k in n.keywords)])]
    assert not bad
