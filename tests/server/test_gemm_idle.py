"""server/gemm_idle.py: deferred CUDA GEMM tuning from the idle serving loop (CPU only, fake extension)."""
import threading
import types

import pytest

from kyojin_core import ext as kext
from kyojin_core import tune
from kyojin_core.server import gemm_idle


@pytest.fixture(autouse=True)
def empty_tune_queue(monkeypatch):
    """kyojin_core.tune's queue is process-wide: GPU tests run earlier in the same process leave keys in it"""
    monkeypatch.setattr(tune, "_TUNERS", [])


class FakeExt:
    def __init__(self, n, fail=False):
        self.n, self.fail, self.calls = n, fail, []

    def hgemm_tune_pending_count(self):
        return self.n

    def hgemm_tune_pending(self, k):
        self.calls.append(k)
        if self.fail:
            raise RuntimeError("boom")
        d = min(k, self.n)
        self.n -= d
        return d


@pytest.fixture
def fake(monkeypatch):
    f = FakeExt(2)
    monkeypatch.setattr(kext, "_EXT", f, raising=False)
    return f


def test_no_loaded_extension_is_a_noop(monkeypatch):
    monkeypatch.setattr(kext, "_EXT", None, raising=False)
    assert gemm_idle.pending() == 0 and gemm_idle.tune_one() == 0


def test_extension_without_the_entry_points_is_a_noop(monkeypatch):
    monkeypatch.setattr(kext, "_EXT", types.SimpleNamespace(), raising=False)
    assert gemm_idle.pending() == 0 and gemm_idle.tune_one() == 0


def test_extension_missing_tune_counters_is_a_noop(monkeypatch):
    # older build: exposes the hook but not the pending counter
    m = types.SimpleNamespace(hgemm_tune_pending=lambda k: 1)
    monkeypatch.setattr(kext, "_EXT", m, raising=False)
    assert gemm_idle.pending() == 0 and gemm_idle.tune_one() == 0


def test_tune_one_tunes_exactly_one_key(fake):
    assert gemm_idle.pending() == 2
    assert gemm_idle.tune_one() == 1 and fake.calls == [1] and gemm_idle.pending() == 1


def test_failure_never_raises(monkeypatch):
    f = FakeExt(1, fail=True)
    monkeypatch.setattr(kext, "_EXT", f, raising=False)
    seen = []
    assert gemm_idle.tune_one(seen.append) == 0 and seen and "boom" in seen[0]


def test_idle_wait_tunes_with_the_lock_released(fake):
    cv = threading.Condition()
    held = []
    orig = fake.hgemm_tune_pending

    def probe(k):
        got = cv.acquire(blocking=False)                  # another thread (a request submit) can take the lock meanwhile
        held.append(got)
        if got:
            cv.release()
        return orig(k)
    fake.hgemm_tune_pending = probe
    with cv:
        gemm_idle.idle_wait(cv, lambda: False, 0.01)
        assert cv._is_owned()                             # the lock is held again on return
    assert held == [True] and fake.n == 1


def test_idle_wait_does_not_tune_when_busy(fake):
    cv = threading.Condition()
    with cv:
        gemm_idle.idle_wait(cv, lambda: True, 0.01)
    assert fake.calls == [] and fake.n == 2


def test_idle_wait_grace_defers_tuning_until_idle_long_enough(fake, monkeypatch):
    import time
    monkeypatch.setattr(gemm_idle, "GRACE_S", 0.2)
    cv = threading.Condition()
    with cv:
        gemm_idle.idle_wait(cv, lambda: False, 0.01, None, time.perf_counter())       # just went idle: a request may follow at once
        assert fake.calls == [] and fake.n == 2
        gemm_idle.idle_wait(cv, lambda: False, 0.01, None, time.perf_counter() - 0.5)  # idle for 0.5 s > grace: tunes
    assert fake.calls == [1] and fake.n == 1


def test_idle_wait_grace_zero_tunes_at_once(fake, monkeypatch):
    import time
    monkeypatch.setattr(gemm_idle, "GRACE_S", 0.0)
    cv = threading.Condition()
    with cv:
        gemm_idle.idle_wait(cv, lambda: False, 0.01, None, time.perf_counter())
    assert fake.calls == [1]


def test_idle_wait_plain_wait_when_nothing_queued(monkeypatch):
    f = FakeExt(0)
    monkeypatch.setattr(kext, "_EXT", f, raising=False)
    cv = threading.Condition()
    with cv:
        gemm_idle.idle_wait(cv, lambda: False, 0.01)
    assert f.calls == []


class _OneTuner:
    last = None

    def __init__(self, n):
        self.n, self.done = n, 0

    def pending(self):
        return self.n

    def idle(self, budget_s):
        self.n -= 1
        self.done += 1
        return 1


def test_self_tuner_keys_run_after_the_extension_queue(monkeypatch, fake):
    from kyojin_core import tune
    t = _OneTuner(2)
    monkeypatch.setattr(tune, "_TUNERS", [t])
    assert gemm_idle.pending() == 4
    assert gemm_idle.tune_one() == 1 and fake.calls == [1] and t.done == 0      # extension first
    gemm_idle.tune_one()
    assert gemm_idle.tune_one() == 1 and t.done == 1 and gemm_idle.pending() == 1  # then one self-tuner key per step


def test_self_tuner_failure_is_logged_not_raised(monkeypatch):
    from kyojin_core import tune
    monkeypatch.setattr(kext, "_EXT", None, raising=False)

    class Boom(_OneTuner):
        def idle(self, budget_s):
            raise RuntimeError("tune boom")
    monkeypatch.setattr(tune, "_TUNERS", [Boom(1)])
    seen = []
    assert gemm_idle.tune_one(seen.append) == 0 and "tune boom" in seen[0]
