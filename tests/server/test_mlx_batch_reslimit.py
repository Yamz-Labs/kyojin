"""A Metal buffer resource limit in a batched decode step: one retry after clear_cache, then the largest lane is parked, a lone lane fails
with the exact Metal message (never the KYOJIN_MEM_BUDGET_GIB one)."""
from collections import defaultdict
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends.lane_store_mlx import MlxLaneStore  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.engine.lanes import fail_end, is_handle_limit, is_oom  # noqa: E402

LIMIT = RuntimeError("[metal::malloc] Resource limit (499000) exceeded")


class _Lanes(dict):
    def __contains__(self, ln):
        return any(v is ln for v in self.values())

    def fail(self, reason, lanes=None, on_lane=None, on_error=None):
        for ln in list(self.values() if lanes is None else lanes):
            on_lane(ln, reason)


class _St(int):
    """a lane state: its number, and the rows it holds"""
    n = 0


class _RT:
    cleared = 0
    active_bytes = staticmethod(lambda: 3 << 30)
    cache_bytes = staticmethod(lambda: 1 << 30)

    @classmethod
    def empty_cache(cls):
        cls.cleared += 1


class _BD:
    def __init__(self, fails):
        self.fails, self.calls = fails, []

    def batch_step(self, sts, toks, **_):
        self.calls.append(len(sts))
        if self.fails and self.fails[0](sts):
            self.fails.pop(0) if len(self.fails) > 1 else None
            raise LIMIT
        am = SimpleNamespace(tolist=lambda: [7] * len(sts))
        return am, None


def _host(monkeypatch, nfed, fails):
    monkeypatch.setattr(MB, "get_runtime", lambda _n: _RT)
    _RT.cleared = 0
    lanes = _Lanes()
    for i, n in enumerate(nfed):
        st = _St(i)
        st.n = n
        lanes[i] = SimpleNamespace(st=st, handover=None, nxt=1, fed=[0] * n, pk=None, cp=None, s=SimpleNamespace(max_new=9, n_gen=0))
    left, freed = [], []
    h = SimpleNamespace(engine=SimpleNamespace(stats=defaultdict(int), log=lambda *_: None, _err=lambda s, e: fail_end(e), prefix=SimpleNamespace(entries={}),
                                               _free_retained=lambda: freed.append(1)), lanes=lanes, _pipe=None,
                        _dsamp=None, spec=False, BD=_BD(fails), idle=[], mx=None, left=left, freed=freed, _defer=None, _mix_waits=lambda: False)
    h._leave = lambda ln, r, extra: left.append((ln, r, extra))
    h._reslimit_diag = lambda ls: MB.Wave._reslimit_diag(h, ls)
    h._reslimit_recover = lambda d, e, r: MB.Wave._reslimit_recover(h, d, e, r)
    h._fail = lambda d, e, w: MB.Wave._fail(h, d, e, w)
    return h


def test_helper_and_classification():
    assert is_handle_limit(LIMIT) and not is_handle_limit(RuntimeError("boom"))
    assert not is_oom(LIMIT) and is_oom(RuntimeError("[metal::malloc] Attempting to allocate 9 bytes"))
    assert fail_end(LIMIT)[0] == "error"


def test_recovered_by_clear_cache_and_one_retry(monkeypatch):
    h = _host(monkeypatch, [10, 20], [lambda s: True, lambda s: False])
    h.BD.fails = [lambda s: not h.BD.calls[1:]]               # fails on the first call only
    out = MlxLaneStore(h).decode(list(h.lanes.values()))
    assert len(out) == 2 and h.left == [] and _RT.cleared == 1 and h.BD.calls == [2, 2]


def test_three_lanes_park_the_largest(monkeypatch):
    h = _host(monkeypatch, [10, 500, 30], [lambda s: 1 in s])  # lane 1 (largest) makes every step fail
    dec = list(h.lanes.values())
    out = MlxLaneStore(h).decode(dec)
    assert [ln.st for ln, _ in out] == [0, 2] and h.left == [] and h._defer[0] is dec[1]
    assert MB.Wave._compose(h, dec) == [dec[0], dec[2]]       # the parked lane waits while others decode
    assert MB.Wave._compose(h, [dec[1]]) == [dec[1]] and h._defer is None


def test_single_lane_reports_metal_message(monkeypatch):
    h = _host(monkeypatch, [40], [lambda s: True])
    assert MlxLaneStore(h).decode(list(h.lanes.values())) == []
    (ln, reason, extra), = h.left
    assert reason == "error" and h.BD.calls == [1, 1] and _RT.cleared == 2 and h.freed == [1]      # held snapshots are Metal buffers too
    assert extra["error"].startswith("Metal buffer resource limit exceeded (active=3.00 GiB, cache=1.00 GiB, lanes=1")
    assert "live_kv_toks=40" in extra["error"] and "KYOJIN_MEM_BUDGET_GIB" not in extra["error"]


def test_a_step_that_failed_after_its_rows_were_taken_is_not_run_again(monkeypatch):
    h = _host(monkeypatch, [10, 20], [lambda s: [setattr(st, "n", st.n + 1) for st in s]])      # the real step advances its lanes, then evaluates
    assert MlxLaneStore(h).decode(list(h.lanes.values())) == []
    assert h.BD.calls == [2] and [r for _, r, _ in h.left] == ["error"] * 2 and "resource limit" in h.left[0][2]["error"]
