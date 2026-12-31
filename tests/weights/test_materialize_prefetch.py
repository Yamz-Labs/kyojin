"""MlxPackWeights.materialize: per-expert safetensors stacks read stack j+1's experts while stack j builds its DevPack (on by default). Every stack must get ITS packs, stacks build in cache order, other objects still materialise. Host only."""
import threading
import time


import pytest

pytest.importorskip("mlx")

from kyojin_core.backends.mlx_pack_backend import MlxPackWeights, MlxStExpertStack


class _Stack(MlxStExpertStack):
    def __init__(self, tag, log):
        self._names, self._dp, self._sw, self.tag, self.log = [tag], None, {}, tag, log

    def packs(self):
        self.log.append(("read0", self.tag, threading.get_ident()))
        time.sleep(0.01)
        self.log.append(("read1", self.tag, threading.get_ident()))
        return [f"pk{self.tag}"]

    def _devpack(self, packs=None):
        if self._dp is None:
            pk = self.packs() if packs is None else packs
            self.log.append(("build0", self.tag, pk[0]))
            time.sleep(0.02)
            self.log.append(("build1", self.tag, pk[0]))
            self._dp = pk[0]
        return self._dp


class _Other:
    def __init__(self, log):
        self.log = log

    def materialize(self):
        self.log.append(("other", "x", None))


def _weights(log, n=6):
    w = object.__new__(MlxPackWeights)
    w.cache = {f"s{i}": _Stack(i, log) for i in range(n)}
    w.cache["o"] = _Other(log)
    return w


def test_materialize_prefetch():
    log = []
    w = _weights(log)
    n, _ = w.materialize()
    assert n == 7
    builds = [e for e in log if e[0] == "build1"]
    assert [b[1] for b in builds] == list(range(6)) and all(b[2] == f"pk{b[1]}" for b in builds)
    assert ("other", "x", None) in log
    assert all(w.cache[f"s{i}"]._dp == f"pk{i}" for i in range(6))
    # overlap: stack j+1 starts reading before stack j's build ends (prefetch)
    pos = {(e[0], e[1]): k for k, e in enumerate(log)}
    overlap = [pos[("read0", j + 1)] < pos[("build1", j)] for j in range(5)]
    assert all(overlap)
    main = threading.get_ident()
    readers = {e[2] for e in log if e[0] == "read0" and e[1] > 0}
    assert main not in readers
