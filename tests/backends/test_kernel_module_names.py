"""every kernel module a torch backend asks its device library for by name (`K._kern("x")`) is in the tree: a name outside torch_kernels.KERNEL_MODULES is an
external module, refused under --native-only, and the server then does not start."""
import ast
from pathlib import Path

CORE = Path(__file__).resolve().parents[2] / "kyojin_core"


def _table():
    tree = ast.parse((CORE / "backends" / "torch_kernels.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "KERNEL_MODULES")


def test_kernel_modules_are_in_tree():
    table, asked = _table(), {}
    for f in CORE.rglob("*.py"):
        src = f.read_text(encoding="utf-8")
        own = f.name == "torch_kernels.py"                              # self._kern of the device library itself; other classes' _kern are Metal kernel tables
        if "K._kern(" not in src and not own:
            continue
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "_kern" and n.args and isinstance(n.args[0], ast.Constant) \
                    and (own or getattr(n.func.value, "attr", None) == "K"):
                asked.setdefault(n.args[0].value, f"{f.relative_to(CORE)}:{n.lineno}")
    assert asked and not {k: v for k, v in asked.items() if k not in table}
    for mod, pkg in table.items():
        assert (CORE / "backends" / Path(*pkg.split(".")) / f"{mod}.py").exists(), mod
