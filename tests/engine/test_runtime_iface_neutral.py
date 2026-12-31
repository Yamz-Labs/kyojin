# SPDX-License-Identifier: MIT
"""Neutrality and runtime-adapter tests for `kyojin_core.engine.runtime_iface` and the decoupled common modules."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from kyojin_core.engine import runtime_iface as RI

REPO_ROOT = Path(__file__).resolve().parents[2]

NEUTRAL_FILES = (
    "kyojin_core/engine/runtime_iface.py",
    "kyojin_core/server/slots.py",
    "kyojin_core/server/fit.py",
    "kyojin_core/server/alloc.py",
    "kyojin_core/server/mem_admit.py",
    "kyojin_core/weights/formats.py",
)

FORBIDDEN_ROOTS = frozenset({"torch", "mlx"})


def _backend_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in FORBIDDEN_ROOTS:
                    hits.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                hits.append((node.lineno, f"from {node.module} import ..."))
    return hits


@pytest.mark.parametrize("relpath", NEUTRAL_FILES)
def test_zero_backend_imports_anywhere_in_file(relpath: str):
    hits = _backend_imports(REPO_ROOT / relpath)
    assert hits == [], f"{relpath} still imports torch/mlx: {hits}"


def test_adapters_conform_to_protocol():
    for name in ("torch", "mlx"):
        rt = RI.get_runtime(name)
        assert isinstance(rt, RI.BackendRuntime)
        assert rt.name == name


def test_custom_runtime_registration_and_dispatch(monkeypatch):
    class FakeArray:
        def __init__(self, shape):
            self.shape = shape

    cleared = []

    class FakeRuntime:
        name = "fake"

        def owns_array(self, obj):
            return isinstance(obj, FakeArray)

        def accel_free_bytes(self, device=None):
            return 123456

        def unified_free_bytes(self):
            return 654321

        def device_allocated_bytes(self, device=None):
            return 4242

        def empty_cache(self, device=None, *, sync=False):
            cleared.append((device, sync))

        def kv_row_bytes(self, state):
            return 512.0 if state else 0.0

        def kv_rows_held(self, state):
            return 16 if state else 0

        def apply_allocator_default(self, setting, *, env=None, backend_mod=None, is_big_pack=None):
            return setting

        def mem_readers(self, phys_footprint_fn=None):
            return (lambda: 1, lambda: 2, phys_footprint_fn, lambda: cleared.append(("admit", False)))

    fake = FakeRuntime()
    RI.register("fake", fake)
    try:
        assert "fake" in RI.registered_names()
        assert RI.get_runtime("fake") is fake
        arr = FakeArray((2, 16))
        assert RI.runtime_for_array(arr) is fake
        act, cache, foot, clear = RI.mem_readers("fake", lambda: 99)
        assert act() == 1 and cache() == 2 and foot() == 99
        clear()
        assert cleared == [("admit", False)]
    finally:
        RI.unregister("fake")
    assert "fake" not in RI.registered_names()


def test_torch_runtime_hooks():
    torch = pytest.importorskip("torch")
    from kyojin_core.server import fit, mem_admit

    rt = RI.get_runtime("torch")
    t = torch.zeros(2, 8, 16, dtype=torch.float16)
    assert rt.owns_array(t) and RI.runtime_for_array(t) is rt

    st = {"L0": {"kk": t, "vv": torch.zeros(2, 8, 16, dtype=torch.float16)}}
    assert fit.kv_row_bytes(st) == 2 * 2 * 16 * 2
    assert fit.kv_rows_held(st) == 8
    assert fit.kv_row_bytes({}) == 0.0
    assert fit.kv_rows_held({}) == 0

    act, cache, foot, clear = mem_admit.torch_readers()
    assert callable(act) and callable(cache) and foot is None and callable(clear)


def test_owns_array_never_imports_an_absent_framework(monkeypatch):
    """a framework that is not loaded owns nothing, and asking must not import it: on a host without mlx the failed import cost 0.8 s per request"""
    import sys

    import kyojin_core.graph.ops as O
    rt = RI.get_runtime("mlx")
    for m in [m for m in sys.modules if m == "mlx" or m.startswith("mlx.")]:
        monkeypatch.delitem(sys.modules, m)
    asked = []
    monkeypatch.setattr(O, "get_ops", lambda name: asked.append(name))
    assert not rt.owns_array(object()) and asked == []


def test_mlx_runtime_hooks():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.server import mem_admit, slots

    rt = RI.get_runtime("mlx")
    arr = mx.array([1.0, 2.0], dtype=mx.float32)
    assert rt.owns_array(arr) and RI.runtime_for_array(arr) is rt

    uf = rt.unified_free_bytes()
    assert uf is not None and uf >= 0
    free = slots.free_bytes()
    assert free is not None and free >= 0
    rt.empty_cache()

    act, cache, foot, clear = mem_admit.mlx_readers()
    assert callable(act) and callable(cache) and callable(foot) and callable(clear)


def test_alloc_default_without_importing_torch():
    from kyojin_core.server import alloc

    got = []
    fake_t = SimpleNamespace(
        version=SimpleNamespace(hip=None),
        cuda=SimpleNamespace(is_available=lambda: True, memory=SimpleNamespace(_set_allocator_settings=got.append)),
        _C=SimpleNamespace(_accelerator_setAllocatorSettings=got.append),
    )
    assert alloc.apply_default({}, fake_t) == "expandable_segments:True"
    assert got == ["expandable_segments:True"]


def test_owns_array_never_imports_a_library_that_is_not_loaded(monkeypatch):
    """a server without the other framework asked every KV buffer of every session whether it belonged to it, and each question ran the failing
    import again: request threads held the GIL for seconds once sessions were kept"""
    import sys
    import kyojin_core.graph.ops as O

    class Absent(RI.ArrayHooks):
        name = "absent_array_library"

    asked = []
    monkeypatch.setattr(O, "get_ops", lambda n: asked.append(n) or SimpleNamespace(is_tensor=lambda o: True))
    assert Absent().owns_array(object()) is False and asked == []
    monkeypatch.setitem(sys.modules, Absent.name, SimpleNamespace())
    assert Absent().owns_array(object()) is True and asked == [Absent.name]
