"""The one start-up / flag-change sequence of every engine (engine/scheduler.EngineLifecycleMixin): the backend only gives the hooks."""
from kyojin_core.engine.scheduler import EngineLifecycleMixin
from kyojin_core.engine.warmup import mem_snapshot


class Host(EngineLifecycleMixin):
    thread_name, ctx, warm_ids = "engine", 1000, [5, 6]

    def __init__(self, fail=None, rebuilds=True):
        self.calls, self.lines, self.stats, self.fail, self.rebuilds = [], [], {}, fail, rebuilds
        self.log = self.lines.append

    def _do(self, name):
        self.calls.append(name)
        if name == self.fail:
            raise RuntimeError("boom " + name)

    def _warm(self):
        self._do("warm")

    def warmup(self):
        self._do("warmup")

    def _after_warm(self):
        self._do("after_warm")

    def _after_reopen(self):
        self._do("after_reopen")

    def _reopen(self):
        self._do("reopen")
        return self.rebuilds

    def _recover(self):
        self.calls.append("recover")

    def _read_long(self, ids):
        self._do("long")
        self.calls.append(len(ids))


def test_a_failed_warm_up_is_reported_and_the_plan_still_runs():
    h = Host(fail="warm")
    h._warm_up()
    assert h.calls == ["warm", "after_warm"] and h.warm_report["error"].endswith("boom warm") and h.warm_report["fit"] is None
    ok = Host()
    ok._warm_up()
    assert ok.warm_report is None


def test_a_flag_change_reopens_warms_and_plans():
    h = Host()
    h._rebuild_for_flags()
    assert h.calls == ["reopen", "warmup", "after_reopen"] and h.stats == {"retraces": 1}
    no = Host(rebuilds=False)
    no._rebuild_for_flags()
    assert no.calls == ["reopen"] and not no.stats
    bad = Host(fail="warmup")
    bad._rebuild_for_flags()
    assert bad.calls == ["reopen", "warmup", "recover"] and not bad.stats


def test_the_long_warm_prompt_never_stops_the_server():
    h = Host()
    h._warm_long()
    assert h.calls == ["long", 936]
    bad = Host(fail="long")
    bad._warm_long()
    assert bad.calls == ["long"] and "skipped" in bad.lines[-1]


def test_memory_reading_has_one_set_of_keys():
    class Rt:
        accel = staticmethod(lambda: True)
        mem_info = staticmethod(lambda: (6 << 30, 8 << 30))
        active_bytes, peak_bytes, cache_bytes = (staticmethod(lambda n=n: n << 30) for n in (1, 3, 2))
    assert mem_snapshot(Rt) == {"active_gb": 1.0, "peak_gb": 3.0, "cache_gb": 2.0, "reserved_gb": 3.0, "device_used_gb": 2.0, "total_memory_gb": 8.0}
    Rt.accel = staticmethod(lambda: False)
    assert mem_snapshot(Rt) == {}
