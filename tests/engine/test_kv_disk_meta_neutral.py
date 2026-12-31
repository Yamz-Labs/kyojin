# SPDX-License-Identifier: MIT
"""Neutrality and core-behavior tests for engine/kv_disk*, server/mlx_meta, engine/cache_policy, and the sampled verify rows."""
from __future__ import annotations

import ast
from pathlib import Path
import types

import numpy as np
import pytest

from kyojin_core.backends import mlx_runtime
from kyojin_core.engine import runtime_iface as RI
from kyojin_core.backends import mlx_memory as MB
from kyojin_core.server import mlx_meta as MM

REPO_ROOT = Path(__file__).resolve().parents[2]
NEUTRAL_FILES = (
    "kyojin_core/engine/kv_disk.py",
    "kyojin_core/engine/kv_disk_adapters.py",
    "kyojin_core/server/mlx_meta.py",
    "kyojin_core/engine/cache_policy.py",
    "kyojin_core/engine/lanes.py",
)
FORBIDDEN_ROOTS = frozenset({"mlx", "torch"})


def _framework_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in FORBIDDEN_ROOTS:
                    hits.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if node.module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                hits.append((node.lineno, f"from {node.module} import ..."))
    return hits


@pytest.mark.parametrize("rel_path", NEUTRAL_FILES)
def test_zero_torch_or_mlx_imports(rel_path: str):
    hits = _framework_imports(REPO_ROOT / rel_path)
    assert hits == [], f"{rel_path} still imports forbidden framework modules: {hits}"


class _FakeRuntime:
    def __init__(self, active: int = 10 * 2**30, rec: int = 128 * 2**30):
        self._active = active
        self._rec = rec
        self._peak = active
        self.cache_limits: list[int] = []
        self.wired_limits: list[int] = []
        self.clears = 0
        self.resets = 0
        self.syncs = 0

    def device_info(self):
        return {"max_recommended_working_set_size": self._rec}

    def active_bytes(self):
        return self._active

    def peak_bytes(self):
        return self._peak

    def reset_peak(self):
        self.resets += 1
        self._peak = self._active

    def set_cache_limit(self, n):
        self.cache_limits.append(int(n))
        return 0

    def set_wired_limit(self, n):
        self.wired_limits.append(int(n))
        return 0

    def empty_cache(self):
        self.clears += 1

    def synchronize(self):
        self.syncs += 1


def test_mlx_meta_wired_limit_and_prefill_peaks(monkeypatch):
    rt = _FakeRuntime(active=20 * 2**30, rec=96 * 2**30)
    monkeypatch.setitem(RI._REGISTRY, "mlx", rt)
    assert MM.apply_wired_limit(rt) == 96 * 2**30
    assert rt.wired_limits == [96 * 2**30]

    def run_rows(n):
        rt._peak = rt._active + n * 2**20

    base, deltas = MM._measure_prefill_peaks((1024, 2048), run_rows)
    assert base == 20 * 2**30
    assert deltas == [1024 * 2**20, 2048 * 2**20]
    assert rt.clears == 3
    assert rt.resets == 3


def test_mlx_budget_prefill_scope_uses_backend_hook(monkeypatch):
    G = 2**30
    rt = _FakeRuntime(active=120 * G, rec=200 * G)

    monkeypatch.setattr(MB, "CACHE_LIMIT", 2 * G)
    monkeypatch.setattr(MB, "free_unified_bytes", lambda _m=None: 20 * G)
    monkeypatch.setattr(mlx_runtime, "try_load_mlx_core", lambda: rt)
    monkeypatch.setitem(RI._REGISTRY, "mlx", rt)
    with MB.prefill_cache_scope(None, 4096) as sc:
        assert sc.raised is True
        assert rt.cache_limits == [8 * G]
    assert rt.cache_limits == [8 * G, 2 * G]
    assert rt.clears == 1

    # When runtime is unavailable (e.g. non-MLX host), scope is a clean no-op
    monkeypatch.setattr(mlx_runtime, "try_load_mlx_core", lambda: None)
    with MB.prefill_cache_scope(None, 4096) as sc:
        assert sc.raised is False


def test_sampled_rows_read_the_device_draws_once_per_round(monkeypatch):
    """tokens() of every request of a round: the device draws come in one read, the requests without one take the host rule"""
    from kyojin_core.spec import sampler as S
    reads = []

    class Row(np.ndarray):
        def tolist(self):
            reads.append(self.shape)
            return np.asarray(self).tolist()
    monkeypatch.setattr(S, "target_row", lambda logits, d, pick, late=None, at=None: np.array([*d, pick]).view(Row) if pick != "host" else None)
    monkeypatch.setattr(S, "host_row", lambda logits, d, pick, at=None: [*d, -1])
    monkeypatch.setattr(S.arrays, "of", lambda x: types.SimpleNamespace(concat=lambda xs: np.concatenate(xs).view(Row)))
    rs = S.SampledRows([40, "host", 41])
    v = types.SimpleNamespace(logits=["l0", "l1", "l2"])
    for _ in range(2):                                            # the lone lane keeps its rule over the rounds
        assert [rs.tokens(v, [[7, 8], [5], [6]], i) for i in range(3)] == [[8, 40], [-1], [41]]
    assert reads == [(3,)] * 2
