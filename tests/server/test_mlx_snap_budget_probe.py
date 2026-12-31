"""Snapshot byte budget of the MLX server (mlx_engine._configure_batch_and_pc): when the static per-row prefill guess leaves no room for any
prefix snapshot (a heavy model: weights > 0.6 of RAM, 8192-row pieces x HEAVY_ROW_BYTES), the real transient is measured once and the budget
recomputed, instead of serving with no prefix reuse at all. Fake mlx module, no GPU."""
import sys
import types

import pytest

pytest.importorskip("mlx")

from kyojin_core.server import mlx_engine as ME
from kyojin_core.backends import mlx_memory
from kyojin_core.server import mlx_meta

GiB = 2 ** 30


class _St:
    engine_chunk = True                       # pinned piece size: pf_chunk = the engine chunk (8192)
    ex = object()

    def rebuild(self):
        return self


def _engine(monkeypatch, active, free, measured):
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.get_active_memory = lambda: active
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    from kyojin_core.engine.runtime_iface import get_runtime
    monkeypatch.setattr(get_runtime("mlx"), "active_bytes", lambda: active)
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: free)
    monkeypatch.setattr(mlx_memory.KB, "wired_bytes", lambda: None)                 # not this machine's wired reading
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 256 * GiB)
    monkeypatch.setattr(mlx_memory, "cache_limit_bytes", lambda: 16 * GiB)
    monkeypatch.setattr(mlx_memory, "lane_kv_bytes", lambda cfg, cap, sb=0, states=None: 1 * GiB)
    monkeypatch.setattr(mlx_meta, "CACHE_INFO", {})
    eng = ME.MlxEngine(lambda: _St(), ctx=4096, log=lambda *a: None, pick=lambda lg: lg, chunk=8192, slots=1)
    eng.st, eng._measured_state_bytes, eng.chunk_override = _St(), 1 * GiB, 8192
    calls = []

    def probe(rows):
        calls.append(rows)
        return measured
    monkeypatch.setattr(eng, "_measure_prefill_transient", probe)
    return eng, calls


def test_heavy_model_with_no_static_room_measures_once(monkeypatch):
    eng, calls = _engine(monkeypatch, active=175 * GiB, free=55 * GiB, measured=6 * GiB)
    eng._configure_batch_and_pc()
    assert calls == [8192]
    # 55 - (16 cache, which holds the 6 measured too + 8 margin, the floor: 5 % of 55 is 2.75) - 1 lane = 30 GiB, half for snapshots
    assert eng._snap_budget_bytes == int((55 * GiB - 16 * GiB - ME.KB.slot_margin(55 * GiB) - 1 * GiB) // 2)
    assert eng._snap_budget_bytes > 0


def test_room_from_the_static_guess_needs_no_probe(monkeypatch):
    eng, calls = _engine(monkeypatch, active=112 * GiB, free=120 * GiB, measured=6 * GiB)
    eng._configure_batch_and_pc()
    assert calls == [] and eng._snap_budget_bytes > 0


@pytest.mark.parametrize("measured", [None, 200 * GiB])
def test_failed_or_huge_probe_stays_zero(monkeypatch, measured):
    eng, calls = _engine(monkeypatch, active=175 * GiB, free=55 * GiB, measured=measured)
    eng._configure_batch_and_pc()
    assert calls == [8192] and eng._snap_budget_bytes == 0
