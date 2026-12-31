"""kyojin_core.tune core on the CPU backend: pick / queue / idle, validity rules, persistence keyed by validators, seed fallback, op version."""
import json
import threading

import pytest

from kyojin_core import tune
from kyojin_core.tune import Close, CpuBackend, Exact, Op, Store, Tuner


class FakeBackend(CpuBackend):
    def __init__(self, arch="testarch"):
        self.arch = arch

    def validators(self):
        return {"backend": "cpu", "arch": self.arch, "runtime": "1"}


def _op(version=1, times=None, bad=(), boom=(), check=None, supports=None, scope=None):
    """variants return [x, 2x]; 'bad' variants return a wrong value, 'boom' ones raise; the fake timer reads `times`"""
    def make(name):
        def fn(x):
            if name in boom:
                raise RuntimeError("no kernel for this shape")
            return [x, 2 * x + (1 if name in bad else 0)]
        fn.variant = name
        return fn
    names = list((times or {"ref": 1.0, "fast": 0.5, "slow": 2.0}).keys())
    return Op("toy", version, {n: make(n) for n in names}, "ref", check or Exact(), lambda key: (int(key[0]),), supports, scope)


def _tuner(tmp_path, times=None, mode="idle", arch="testarch", seed=None):
    t = times or {"ref": 1.0, "fast": 0.5, "slow": 2.0}
    st = Store(FakeBackend(arch).validators(), dir=str(tmp_path / "user"), seed_dir=str(seed or tmp_path / "seed"))
    return Tuner(FakeBackend(arch), st, mode=mode, timer=lambda fn, inputs: t[fn.variant])


def test_unknown_key_runs_reference_then_idle_tunes_and_persists(tmp_path):
    op, tu = _op(), _tuner(tmp_path)
    assert tu.pick(op, (8,)) == "ref" and tu.pending() == 1
    assert tu.pick(op, (8,)) == "ref" and tu.pending() == 1           # queued once
    assert tu.idle(10.0) == 1 and tu.pending() == 0
    assert tu.pick(op, (8,)) == "fast"
    d = json.load(open(tmp_path / "user" / "toy.json"))
    assert d["validators"]["arch"] == "testarch" and d["validators"]["op_version"] == "1"
    assert d["entries"]["8"]["ms"] == {"ref": 1.0, "fast": 0.5, "slow": 2.0}
    fresh = _tuner(tmp_path)                                          # a new process reads the winner, no timing
    assert fresh.pick(op, (8,)) == "fast" and fresh.pending() == 0


def test_first_mode_tunes_inline_and_off_mode_never(tmp_path):
    assert _tuner(tmp_path / "a", mode="first").pick(_op(), (4,)) == "fast"
    off = _tuner(tmp_path / "b", mode="off")
    assert off.pick(_op(), (4,)) == "ref" and off.pending() == 0


def test_invalid_and_failing_variants_are_never_picked(tmp_path):
    tu = _tuner(tmp_path, mode="first")
    ent = tu.tune(_op(bad=("fast",)), (3,))
    assert ent["pick"] == "ref" and ent["invalid"] == {"fast": "check"}
    ent = tu.tune(_op(boom=("fast",)), (5,))
    assert ent["pick"] == "ref" and ent["invalid"]["fast"].startswith("RuntimeError")


def test_tolerance_check_accepts_reordered_math():
    be = CpuBackend()
    assert Close(0.0, 1e-3)(be, [1000.0, 1.0], [1000.4, 1.0]) and not Close(0.0, 1e-4)(be, [1000.0, 1.0], [1000.4, 1.0])
    assert not Close(1.0, 1.0)(be, [1.0, 2.0], [1.0])                 # shape change = invalid
    assert Exact()(be, [[1, 2], [3]], [[1, 2], [3]]) and not Exact()(be, [1, 2], [1, 3])


def test_reference_wins_ties_and_supports_filters(tmp_path):
    tu = _tuner(tmp_path, times={"ref": 1.0, "fast": 1.0, "slow": 2.0}, mode="first")
    assert tu.pick(_op(times={"ref": 1.0, "fast": 1.0, "slow": 2.0}), (2,)) == "ref"
    tu2 = _tuner(tmp_path / "s", mode="first")
    ent = tu2.tune(_op(supports=lambda v, key: v != "fast"), (2,))
    assert ent["pick"] == "ref" and "fast" not in ent["ms"]


def test_margin_keeps_the_reference_on_a_noise_level_win(tmp_path):
    times = {"ref": 1.0, "fast": 0.98, "slow": 2.0}
    op = _op(times=times)
    op.margin = 0.03
    assert _tuner(tmp_path / "a", times=times, mode="first").pick(op, (1,)) == "ref"          # 2 % < 3 % margin
    times2 = {"ref": 1.0, "fast": 0.9, "slow": 2.0}
    op2 = _op(times=times2)
    op2.margin = 0.03
    assert _tuner(tmp_path / "b", times=times2, mode="first").pick(op2, (1,)) == "fast"


def test_other_machine_or_op_version_is_ignored(tmp_path):
    op = _op()
    _tuner(tmp_path, mode="first").pick(op, (8,))
    assert _tuner(tmp_path, arch="otherarch").pick(op, (8,)) == "ref"           # file of another arch: not applied
    assert _tuner(tmp_path).pick(_op(version=2), (8,)) == "ref"                  # variants changed: old winners dropped


def _seed(tmp_path, entries, arch="testarch", version="1"):
    seed = tmp_path / "seed"
    seed.mkdir(parents=True, exist_ok=True)
    v = {**FakeBackend(arch).validators(), "op": "toy", "op_version": version}
    json.dump({"validators": v, "entries": entries}, open(seed / f"toy_{arch}.json", "w"))
    return seed


def test_seed_alone_gives_its_picks_with_zero_timing(tmp_path):
    seed = _seed(tmp_path, {"8": {"pick": "slow", "ms": {}, "invalid": {}}, "16": {"pick": "fast", "ms": {}, "invalid": {}}})
    calls = []
    st = Store(FakeBackend().validators(), dir=str(tmp_path / "fresh_store"), seed_dir=str(seed))
    tu = Tuner(FakeBackend(), st, mode="idle", timer=lambda fn, inputs: calls.append(1) or 1.0)
    assert tu.pick(_op(), (8,)) == "slow" and tu.lookup(_op(), (16,)) == "fast"
    assert calls == [] and tu.pending() == 0 and not (tmp_path / "fresh_store").exists()      # nothing timed, queued or written


def test_user_store_updates_the_seed_and_seed_is_never_written(tmp_path):
    op, seed = _op(), _seed(tmp_path, {"8": {"pick": "slow", "ms": {}, "invalid": {}}, "4": {"pick": "slow", "ms": {}, "invalid": {}}})
    _tuner(tmp_path, mode="first").tune(op, (8,))                                # user store: 8 -> fast
    tu = _tuner(tmp_path)
    assert tu.pick(op, (8,)) == "fast" and tu.pick(op, (4,)) == "slow"            # user wins per key, seed fills the rest
    assert json.load(open(seed / "toy_testarch.json"))["entries"]["8"]["pick"] == "slow"
    assert _tuner(tmp_path, arch="otherarch").pick(op, (4,)) == "ref"              # another arch: neither file applies


def test_user_dir_follows_xdg_cache_home(monkeypatch, tmp_path):
    from kyojin_core.tune import core
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "x"))
    assert core.user_dir() == str(tmp_path / "x" / "kyojin" / "tune")
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    assert core.user_dir() == str(tmp_path / "h" / ".cache" / "kyojin" / "tune")


def test_save_merges_entries_written_by_another_process(tmp_path):
    op = _op()
    a, b = _tuner(tmp_path, mode="first"), _tuner(tmp_path, mode="first")
    a.entries(op), b.entries(op)
    a.tune(op, (1,))
    b.tune(op, (2,))
    assert set(json.load(open(tmp_path / "user" / "toy.json"))["entries"]) == {"1", "2"}


def test_scope_wraps_the_timing(tmp_path):
    seen = []

    class Scope:
        def __init__(self, key):
            self.key = key

        def __enter__(self):
            seen.append(("in", self.key))

        def __exit__(self, *a):
            seen.append(("out", self.key))

    _tuner(tmp_path, mode="first").tune(_op(scope=Scope), (7,))
    assert seen == [("in", (7,)), ("out", (7,))]


def test_registry_idle_all_spends_the_budget_across_tuners(tmp_path, monkeypatch):
    monkeypatch.setattr(tune, "_TUNERS", [])             # tuners left queued by earlier tests would spend the budget first
    op = _op()
    t1, t2 = tune.register(_tuner(tmp_path / "1")), tune.register(_tuner(tmp_path / "2"))
    t1.pick(op, (1,)), t2.pick(op, (2,))
    assert tune.pending() == 2
    assert tune.idle_all(10.0) == 2 and t1.pending() == 0 and t2.pending() == 0


def test_pick_is_thread_safe(tmp_path):
    op, tu = _op(), _tuner(tmp_path)
    ths = [threading.Thread(target=lambda i=i: tu.pick(op, (i % 4,))) for i in range(32)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert tu.pending() == 4


def test_bad_mode_and_reference_rejected():
    with pytest.raises(ValueError):
        Tuner(FakeBackend(), Store({}), mode="sometimes")
    with pytest.raises(ValueError):
        Op("x", 1, {"a": len}, "b", Exact(), lambda k: ())


def test_a_load_spike_during_one_variant_does_not_decide_the_pick(tmp_path):
    """variants are timed in interleaved rounds, min per variant: a spike that hits one variant's timing once (another process on a
    shared GPU) cannot make it lose, nor order effects make it win"""
    seq = {"ref": [1.0, 1.0, 1.0], "fast": [9.0, 0.5, 0.5], "slow": [2.0, 2.0, 2.0]}
    order = []

    def timer(fn, inputs):
        order.append(fn.variant)
        return seq[fn.variant].pop(0)
    st = Store(FakeBackend().validators(), dir=str(tmp_path / "user"), seed_dir="")
    ent = Tuner(FakeBackend(), st, mode="first", timer=timer).tune(_op(), (8,))
    assert ent["pick"] == "fast" and ent["ms"] == {"ref": 1.0, "fast": 0.5, "slow": 2.0}
    assert order == ["ref", "fast", "slow"] * 3                                    # interleaved, not variant by variant


def test_rounds_of_one_and_invalid_variants_are_not_timed(tmp_path):
    seen = []
    st = Store(FakeBackend().validators(), dir=str(tmp_path / "user"), seed_dir="")
    tu = Tuner(FakeBackend(), st, mode="first", rounds=1, timer=lambda fn, inputs: seen.append(fn.variant) or 1.0)
    ent = tu.tune(_op(times={"ref": 1, "fast": 1, "slow": 1}, bad=("slow",)), (8,))
    assert seen == ["ref", "fast"] and ent["invalid"] == {"slow": "check"}
