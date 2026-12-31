# SPDX-License-Identifier: MIT
"""Suite-wide environment guard: a test that leaves the environment changed silently changes every later test (TorchRef turns
torch.use_deterministic_algorithms on for the whole process when KYOJIN_DETERMINISTIC=1; tools that list the parent's KYOJIN_* flags see
strays). The whole os.environ is copied when a test starts and put back after it (changed values reset, added variables removed, removed
ones set again), torch's deterministic mode too, and the test that changed them is named on stderr with the variable names. Only
PYTEST_CURRENT_TEST is left alone (pytest rewrites it at every phase). The KYOJIN_* a test file writes at its import hold for the tests of that file
alone (ModuleEnv: every file is imported before the first test runs, so they used to reach all of them). Seen leaks: test_quality_gate's determinism test (KYOJIN_DETERMINISTIC=1
after a delenv of absent names); a test importing the V1 kyojin_mlx package (its __init__ runs flags.apply_defaults:
every bool lever's default written into os.environ) made later tools see KYOJIN_GATHER_ROOF=0, KYOJIN_ROUTED_FX=0 ... as parent flags."""
import os
import sys

import pytest

IGNORED = frozenset({"PYTEST_CURRENT_TEST"})


def _snapshot() -> dict:
    return {k: v for k, v in os.environ.items() if k not in IGNORED}


def _torch_state():
    t = sys.modules.get("torch")                       # never import torch here: the MLX venv has none
    if t is None or not hasattr(t, "are_deterministic_algorithms_enabled"):
        return None
    return (bool(t.are_deterministic_algorithms_enabled()), bool(t.is_deterministic_algorithms_warn_only_enabled()))


def _mlx_device():
    mx = sys.modules.get("mlx.core")                   # never import mlx here: torch-only venvs have none
    if mx is None or not hasattr(mx, "default_device") or not hasattr(mx, "set_default_device"):
        return None
    try:
        return mx.default_device()
    except Exception:                                  # noqa: BLE001
        return None


def restore(env0: dict) -> list:
    """put os.environ back to env0 (changed values reset, added variables removed, removed ones set again); returns the changed names"""
    now = _snapshot()
    changed = sorted(k for k in set(now) | set(env0) if now.get(k) != env0.get(k))
    for k in changed:
        if k in env0:
            os.environ[k] = env0[k]
        else:
            os.environ.pop(k, None)
    return changed


class ModuleEnv:
    """the KYOJIN_* values each test module set while it was imported: taken back after its collection, given to its own tests only"""

    def __init__(self):
        self.base, self.own = {}, {}                   # name -> value of the session (None: absent); module path -> {name: value}

    @staticmethod
    def flags() -> dict:
        return {k: v for k, v in os.environ.items() if k.startswith("KYOJIN_")}

    def collected(self, path: str, before: dict) -> None:
        now = self.flags()
        diff = {k: now.get(k) for k in {*now, *before} if now.get(k) != before.get(k)}
        if diff:
            self.own.setdefault(path, {}).update(diff)
            for k in diff:
                self.base.setdefault(k, before.get(k))
            self._put({k: before.get(k) for k in diff})

    def enter(self, path: str) -> None:
        """the environment of a test of module `path`, before its fixtures"""
        self._put({**self.base, **self.own.get(path, {})})

    @staticmethod
    def _put(values: dict) -> None:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


MODULE_ENV = ModuleEnv()


def _drop_stale_op_tables() -> None:
    """an op table first built under a stub mlx.core keeps the stub: the fixture evicts the module, the cached instance must go with it"""
    tables = getattr(sys.modules.get("kyojin_core.graph.ops"), "_TABLES", {})
    for name, table in list(tables.items()):
        cls = type(table)
        if getattr(sys.modules.get(cls.__module__), cls.__name__, None) is not cls:
            del tables[name]


@pytest.fixture(autouse=True)
def _env_state_restored(request):
    env0 = _snapshot()
    tor0 = _torch_state()
    mlx0 = _mlx_device()
    yield
    changed = restore(env0)
    _drop_stale_op_tables()
    tor1 = _torch_state()
    want = tor0 or (False, False)                      # torch imported during the test: its default (off)
    if tor1 is not None and tor1 != want:
        sys.modules["torch"].use_deterministic_algorithms(want[0], warn_only=want[1])
        changed.append("torch.use_deterministic_algorithms")
    mlx1 = _mlx_device()
    if mlx0 is not None and mlx1 is not None and mlx1 != mlx0:
        sys.modules["mlx.core"].set_default_device(mlx0)
        changed.append("mlx.default_device")
    if changed:
        print(f"\nenv_guard: {request.node.nodeid} left {', '.join(changed)} changed (restored)", file=sys.stderr)
