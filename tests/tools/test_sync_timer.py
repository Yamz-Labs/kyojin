"""SyncTimer empty-node overhead correction (pure arithmetic, no torch / GPU needed)."""
import os, sys, types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from opprof import timers as TM  # noqa: E402


class _FakeCuda:
    def synchronize(self):
        pass


def test_sync_timer_overhead_correction():
    t = TM.SyncTimer(types.SimpleNamespace(cuda=_FakeCuda()))
    t.overhead_s = 0.001
    t.start = lambda: None
    t.node_s = {"a": 0.010, "b": 0.0015, "c": 0.0002}
    t.calls = {"a": 2, "b": 1, "c": 1}
    r = t.stop()
    assert r["sync_raw_node_s"] == pytest.approx(0.0117)
    assert r["sync_overhead_s"] == 0.001
    assert r["node_s"]["a"] == pytest.approx(0.008)
    assert r["node_s"]["b"] == pytest.approx(0.0005)
    assert r["node_s"]["c"] == 0.0            # clamped, never negative
