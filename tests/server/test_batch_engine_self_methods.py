"""every self.<name>(...) call in a serving engine resolves on its class (a mixin dropped from the bases once left _advance / _prefill_end undefined)"""
import ast
import inspect

import pytest

pytest.importorskip("torch")
from kyojin_core.server import batch_engine as be
from kyojin_core.server import mlx_batch as mb


def _missing_self_calls(module, cls) -> list:
    tree = ast.parse(inspect.getsource(module))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls.__name__)
    assigned = {a.attr for a in ast.walk(tree) if isinstance(a, ast.Attribute) and isinstance(a.ctx, ast.Store)
                and isinstance(a.value, ast.Name) and a.value.id == "self"}
    called = {n.func.attr for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"}
    return sorted(m for m in called if not hasattr(cls, m) and m not in assigned)


def test_every_self_method_call_resolves():
    missing = _missing_self_calls(be, be.BatchGraphEngine)
    assert not missing, f"self.<m>() with no definition on BatchGraphEngine: {missing}"


def test_every_self_method_call_resolves_mlx_wave():
    missing = _missing_self_calls(mb, mb.Wave)
    assert not missing, f"self.<m>() with no definition on MLX Wave: {missing}"
