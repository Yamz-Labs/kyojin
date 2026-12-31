"""Every class pack_bind.py's binder instantiates must exist at module level (a lost `class` header once left MlxExl3MultiLinear as dead code
inside a function: NameError at the first DS4.1 EXL3 load)."""
import ast
import os

SRC = os.path.join(os.path.dirname(__file__), "..", "..", "kyojin_core", "backends", "mlx_pack_backend.py")


def test_instantiated_classes_are_defined_at_module_level():
    tree = ast.parse(open(SRC).read())
    top = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
    top |= {n.id for a in tree.body if isinstance(a, ast.Assign) for t in a.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    top |= {a.asname or a.name for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    called = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id.startswith(("Mlx", "_Exl3"))}   # calls and factory aliases
    assert called, "no Mlx* call found: the check is vacuous"
    assert {"MlxExl3MultiLinear", "MlxQuantLinear"} <= called
    assert called - top == set(), f"called but never defined at module level: {sorted(called - top)}"


def test_release_source_keeps_the_source_for_unmaterialised_safetensors_expert_stacks():
    """A lazy StExpertStack reads ws.get() at its first forward: release_source must not close the source before (ERNIE generic arm: '0 tensors')."""
    from kyojin_core.weights.pack_bind import _PackWeightsBase
    from kyojin_core.weights.pack_objects import StExpertStack

    class Src:
        closed = 0
        def close(self): Src.closed += 1

    class Pool:
        closed = 0
        def close(self): Pool.closed += 1

    w = object.__new__(_PackWeightsBase)
    w.ws, w._pool, w._owns_ws = Src(), Pool(), True
    st = StExpertStack(w, ["layers.1.moe.experts.0.gate.weight"])
    st._devpack = lambda: None                                         # release_source packs stacks eagerly (0eadae46); one that stays unpacked keeps the source
    w.cache = {"x": st}
    w.release_source()
    assert Src.closed == 0
    st._dp = object()                                                  # materialised: the source can go
    w.release_source()
    assert Src.closed == 1
    st2 = StExpertStack(w, ["layers.2.moe.experts.0.gate.weight"])
    st2._devpack = lambda: setattr(st2, "_dp", object())               # the eager pack in release_source materialises it: the source closes in the same call
    w.cache = {"y": st2}
    w.release_source()
    assert Src.closed == 2
