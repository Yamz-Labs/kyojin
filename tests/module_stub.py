# SPDX-License-Identifier: MIT
"""Stand a fake in for a submodule for one test.

`sys.modules` alone is not enough: `from package import sub` reads the attribute of the package first, and a real import made by any earlier test
leaves it there. The stub was then skipped, and the test passed alone and failed in the suite."""
import importlib
import sys
from types import ModuleType


def stub_module(monkeypatch, name: str, mod):
    """`mod` stands for the module `name` ("package.sub") until the test ends; None: it cannot be imported"""
    package, leaf = name.rsplit(".", 1)
    parent = importlib.import_module(package)
    monkeypatch.setitem(sys.modules, name, mod)
    if mod is None:
        monkeypatch.delattr(parent, leaf, raising=False)
    else:
        monkeypatch.setattr(parent, leaf, mod, raising=False)


def drop_stubbed_triton_imports():
    """forget the kyojin_core modules first imported under a stand-in `triton`: they stay bound to it, and a later test would get kernels that
    are plain Python functions. Call it once monkeypatch has undone its stubs."""
    for name, mod in list(sys.modules.items()):
        if not name.startswith("kyojin_core.") or getattr(mod, "__file__", None) is None or mod.__name__ != name:     # real imports only, no stand-in
            continue
        if any(isinstance(v, ModuleType) and v.__name__.split(".")[0] == "triton" and not hasattr(v, "__file__") for v in list(vars(mod).values())):
            del sys.modules[name]
            package, leaf = name.rsplit(".", 1)
            if getattr(sys.modules.get(package), leaf, None) is mod:
                delattr(sys.modules[package], leaf)
