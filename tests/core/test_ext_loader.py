# SPDX-License-Identifier: MIT
"""Tests for the in-tree native `kyojin_core.ext` loader and zero-exllamav3 isolation."""
from __future__ import annotations

import ast
import os
import pathlib
import sys
import types

import pytest

from kyojin_core import ext as ext_mod
from kyojin_core import identity


EXT_ROOT = pathlib.Path(ext_mod.__file__).resolve().parent


def test_ext_subpackages_have_no_exllamav3_imports():
    """In-tree `exl3_linear.py`, `gdn_fn/`, and `fla/` must never import `exllamav3`."""
    checked = 0
    offenders: list[str] = []
    for sub in (EXT_ROOT / "exl3_linear.py", EXT_ROOT / "gdn_fn", EXT_ROOT / "fla", EXT_ROOT / "attn_fn"):
        files = [sub] if sub.is_file() else sorted(sub.rglob("*.py"))
        for py in files:
            checked += 1
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "exllamav3" or alias.name.startswith("exllamav3."):
                            offenders.append(f"{py.relative_to(EXT_ROOT)}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "exllamav3" or mod.startswith("exllamav3."):
                        offenders.append(f"{py.relative_to(EXT_ROOT)}:{node.lineno}: from {mod}")
    assert checked >= 15
    assert not offenders, "Unexpected exllamav3 imports in kyojin_core/ext:\n" + "\n".join(offenders)


def test_load_ext_blocks_fallback_under_native_only(monkeypatch):
    """When no native .so exists and KYOJIN_NATIVE_ONLY=1, load_ext raises NativeOnlyError."""
    ext_mod.reset_cache()
    identity.clear_external()
    monkeypatch.setattr(ext_mod, "_find_native_so", lambda: None)
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    with pytest.raises(identity.NativeOnlyError):
        ext_mod.load_ext()
    assert not ext_mod.is_native()
    ext_mod.reset_cache()


def test_load_ext_prefers_native_so_and_stays_native(monkeypatch):
    """When a native .so is discovered, load_ext loads it without touching identity external_deps."""
    pytest.importorskip("torch")
    ext_mod.reset_cache()
    identity.clear_external()
    fake = types.SimpleNamespace(__name__="kyojin_ext", __file__="/fake/kyojin_ext.so")
    monkeypatch.setattr(ext_mod, "_find_native_so", lambda: "/fake/kyojin_ext.so")
    monkeypatch.setattr(ext_mod, "_load_so", lambda path, mod_name="kyojin_ext": fake)
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    mod = ext_mod.load_ext()
    assert mod is fake
    assert ext_mod.is_native() is True
    assert identity.external_deps() == []
    assert identity.identity("hip")["native"] is True
    ext_mod.reset_cache()


def test_kyojin_ext_so_env_override(monkeypatch, tmp_path):
    """KYOJIN_EXT_SO pointing to a file is discovered by _find_native_so / has_native_ext."""
    p = tmp_path / "kyojin_ext.so"
    p.write_bytes(b"")
    monkeypatch.setenv("KYOJIN_EXT_SO", str(p))
    assert ext_mod._find_native_so() == str(p)
    assert ext_mod.has_native_ext() is True


def test_recurrent_kernel_packages_import_only_modules_that_exist():
    """the GDN / KDA / hc packages load only on a GPU box: a module deleted under them must fail here, on CPU"""
    ext = pathlib.Path(__file__).resolve().parents[2] / "kyojin_core" / "ext"
    for path in [p for d in ("fla", "gdn_fn", "hc_fn") for p in (ext / d).rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level and node.module:
                target = path.parents[node.level - 1].joinpath(*node.module.split("."))
                assert target.with_suffix(".py").exists() or target.is_dir(), f"{path.name}:{node.lineno} imports missing {node.module!r}"
