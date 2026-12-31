"""Collection guard: every test module collects in a venv that lacks torch (the Mac / MLX venv) or lacks mlx (Linux torch venvs).

A test module that needs a backend at import time, directly (`import torch`) or through kyojin_core (`from kyojin_core.backends.torch_ref
import ...`, whose module level imports torch), must call pytest.importorskip("<backend>") BEFORE that import. Otherwise collection
errors out in the other venv and the whole run reports ERRORs instead of skips. Pure AST: nothing is imported."""
import ast
import functools
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(ROOT, "tests")
PKG = os.path.join(ROOT, "kyojin_core")
BACKEND = {"torch": "torch", "triton": "torch", "mlx": "mlx", "mlx_lm": "mlx", "mlx_vlm": "mlx"}   # import root -> the backend to skip on


def _top_level(body):
    """module-level statements, in order; a try / if / with / function body is a guard (it may catch or not run), not module level"""
    return [n for n in body if isinstance(n, (ast.Import, ast.ImportFrom, ast.Expr, ast.Assign))]


def _module_file(dotted):
    """kyojin_core.a.b -> its .py (or package __init__), None if it is not a kyojin_core module"""
    parts = dotted.split(".")
    if parts[0] != "kyojin_core":
        return None
    base = os.path.join(ROOT, *parts)
    for p in (base + ".py", os.path.join(base, "__init__.py")):
        if os.path.isfile(p):
            return p
    return None


def _targets(node, path):
    """the absolute dotted modules an import statement executes (packages on the way included), with its external roots"""
    if isinstance(node, ast.Import):
        names = [a.name for a in node.names]
    else:
        mod = node.module or ""
        if node.level:                                                       # relative import inside kyojin_core
            pkg = os.path.relpath(os.path.dirname(path), ROOT).split(os.sep)
            pkg = pkg[:len(pkg) - (node.level - 1)]
            mod = ".".join(pkg + ([mod] if mod else []))
        names = [mod] + [f"{mod}.{a.name}" for a in node.names]               # `from pkg import sub` may load the submodule pkg.sub
    out = set()
    for n in names:
        parts = n.split(".")
        out.update(".".join(parts[:i]) for i in range(1, len(parts) + 1))
    return out


@functools.lru_cache(maxsize=None)
def _direct(path):
    """(backends, kyojin_core files) the module-level imports of one file name"""
    need, subs = set(), set()
    for node in _top_level(ast.parse(open(path, encoding="utf-8").read()).body):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        for t in _targets(node, path):
            root = t.split(".")[0]
            if root in BACKEND:
                need.add(BACKEND[root])
            sub = _module_file(t)
            if sub and sub != path:
                subs.add(sub)
    return frozenset(need), frozenset(subs)


@functools.lru_cache(maxsize=None)
def _needs(path):
    """backends a kyojin_core module needs at import time (module-level imports, transitively); each file is read once"""
    need, seen, todo = set(), {path}, [path]
    while todo:
        n, subs = _direct(todo.pop())
        need |= n
        todo += subs - seen
        seen |= subs
    return frozenset(need)


def _skipped(node):
    """the module an `importorskip("x")` statement skips on (bare call or assignment), else None"""
    call = node.value if isinstance(node, (ast.Expr, ast.Assign)) else None
    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "importorskip" \
            and call.args and isinstance(call.args[0], ast.Constant):
        return BACKEND.get(str(call.args[0].value).split(".")[0])
    return None


def unguarded(path):
    """[(line, backend, import)] of the module-level imports of a test file that need a backend not importorskip'ed before them"""
    tree = ast.parse(open(path, encoding="utf-8").read())
    skipped, bad = set(), []
    for node in _top_level(tree.body):
        s = _skipped(node)
        if s:
            skipped.add(s)
            continue
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        need = set()
        for t in _targets(node, path):
            root = t.split(".")[0]
            if root in BACKEND:
                need.add(BACKEND[root])
            sub = _module_file(t)
            if sub:
                need |= _needs(sub)
        for b in sorted(need - skipped):
            bad.append((node.lineno, b, ast.get_source_segment(open(path, encoding="utf-8").read(), node)))
    return bad


def _test_modules():
    for dp, dn, fn in os.walk(TESTS):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in sorted(fn):
            if f.endswith(".py") and (f.startswith("test_") or f == "conftest.py"):
                yield os.path.join(dp, f)


def test_every_backend_import_in_a_test_module_is_importorskip_guarded():
    bad = [f"{os.path.relpath(p, ROOT)}:{ln}: needs {b} at import ({src.splitlines()[0]}): add pytest.importorskip(\"{b}\") above it"
           for p in _test_modules() for ln, b, src in unguarded(p)]
    assert not bad, "\n".join(bad)


def test_the_guard_sees_direct_and_indirect_backend_imports(tmp_path):
    p = tmp_path / "test_x.py"
    p.write_text("import pytest\nimport torch\n")
    assert [b for _, b, _ in unguarded(str(p))] == ["torch"]
    p.write_text("import pytest\npytest.importorskip('torch')\nimport torch\n")
    assert unguarded(str(p)) == []
    p.write_text("import pytest\nimport torch\npytest.importorskip('torch')\n")             # after the import is too late
    assert [b for _, b, _ in unguarded(str(p))] == ["torch"]
    p.write_text("import pytest\nmx = pytest.importorskip('mlx.core')\nimport torch\n")      # the wrong backend does not cover it
    assert [b for _, b, _ in unguarded(str(p))] == ["torch"]
    p.write_text("from kyojin_core.backends.torch_ref import TorchRef\n")                   # through kyojin_core (torch at its module level)
    assert [b for _, b, _ in unguarded(str(p))] == ["torch"]
    p.write_text("def test_a():\n    import torch\n")                                      # lazy: a test body may need it, collection does not
    assert unguarded(str(p)) == []


def test_backend_free_kyojin_core_modules_stay_free():
    assert _needs(_module_file("kyojin_core.server.http")) == frozenset()
    assert _needs(_module_file("kyojin_core.chat")) == frozenset()
    assert _needs(_module_file("kyojin_core.backends.torch_ref")) == {"torch"}


@pytest.mark.parametrize("dotted", ["kyojin_core.backends.mlx"])
def test_mlx_backend_needs_mlx(dotted):
    assert "mlx" in _needs(_module_file(dotted))
