"""CPU-only: runtime memory-pressure relief on unified memory (stubbed runtime, memory readings and clock; no MLX)."""
import collections
import math
import threading
from types import SimpleNamespace

import pytest

from kyojin_core.backends import mlx_memory
from kyojin_core.engine import cache_policy, kv_budget, runtime_iface, startup
from kyojin_core.engine.prefix_cache import PrefixCache, prefix_digests
from kyojin_core.engine.stepper_prefix import StepperPrefixMixin
from kyojin_core.server import mlx_batch, mlx_meta

G = 2 ** 30
NEED = int(0.04 * 256 * G)


class Runtime:
    def __init__(self, active=198 * G):
        self.lim, self.clears, self.active = 8 * G, 0, active

    def device_info(self):
        return {"max_recommended_working_set_size": 243 * G}

    def active_bytes(self):
        return self.active

    def set_cache_limit(self, n):
        prev, self.lim = self.lim, int(n)
        return prev

    def empty_cache(self):
        self.clears += 1


class Entries:
    snapshot = restore = staticmethod(lambda e: e)
    nbytes = staticmethod(lambda e: G)
    shared_parts = staticmethod(lambda e: {})


class Memory:
    """the reclaimable reading: `free`, plus 1 GiB per snapshot gone from `prefix`; counts the polls"""

    def __init__(self):
        self.free, self.now, self.reads, self.prefix, self.held = 100 * G, 1000.0, 0, None, 0

    def read(self):
        self.reads += 1
        gone = 0 if self.prefix is None else self.held - len(self.prefix.entries)
        return self.free + gone * G

    def tick(self):
        self.now += mlx_meta.PRESSURE_POLL_S


@pytest.fixture
def env(monkeypatch):
    rt, mem = Runtime(), Memory()
    monkeypatch.setitem(runtime_iface._REGISTRY, "mlx", rt)
    monkeypatch.setattr(kv_budget, "reclaimable_bytes", mem.read)
    monkeypatch.setattr(kv_budget, "physical_ram_bytes", lambda: 256 * G)
    monkeypatch.setattr(mlx_memory, "time", SimpleNamespace(monotonic=lambda: mem.now))
    monkeypatch.setattr(mlx_memory, "CACHE_LIMIT", 8 * G)
    monkeypatch.setattr(mlx_memory, "CACHE_GOV", {})
    monkeypatch.setattr(mlx_memory, "PRESSURE", {"at": None, "on": False, "floor": 0, "limit": None, "previous": 0})
    monkeypatch.setattr(mlx_meta, "CACHE_INFO", dict(mlx_meta.CACHE_INFO))
    monkeypatch.setattr(mlx_memory, "CACHE_INFO", mlx_meta.CACHE_INFO)
    monkeypatch.setattr(mlx_memory._flags, "value", lambda *a, **kw: None)
    return rt, mem


def _cache(n):
    pc = PrefixCache(Entries(), 0, math.inf)
    prompts = [[i] * 4 + [99] for i in range(n)]
    keys = [prefix_digests(p, [4])[0] for p in prompts]
    for k in keys:
        pc.store(k, object())
    return pc, prompts, keys


def test_static_budget_is_the_whole_wired_limit():
    assert startup.safe_budget(256 * G, 243 * G) == 243 * G


def test_threshold_is_a_minimal_os_reserve():
    assert cache_policy.pressure_threshold_bytes(mlx_meta, 256 * G) == NEED
    for ram in (64, 128):
        assert cache_policy.pressure_threshold_bytes(mlx_meta, ram * G) == 8 * G


def test_heavy_model_arms_the_governor_below_the_long_context(env):
    rt, _ = env
    lim = mlx_memory.apply_cache_after_load(None, log=lambda *a: None, ctx_tokens=262144)
    assert lim == rt.lim == 8 * G                                    # armed, not applied
    assert mlx_memory.CACHE_GOV == {"base": 8 * G, "floor": 2 * G, "rec": 243 * G, "cur": 8 * G}
    mlx_memory.cache_gov_update(None, 1000)
    assert rt.lim == 8 * G
    rt.active = 230 * G                                              # the working set got tight
    mlx_memory.cache_gov_update(None, 1000)
    assert rt.lim == 2 * G


def test_light_model_stays_unarmed(env):
    rt, _ = env
    rt.active = 40 * G
    mlx_memory.apply_cache_after_load(None, log=lambda *a: None, ctx_tokens=262144)
    assert mlx_memory.CACHE_GOV == {}


def test_no_op_at_or_above_the_threshold(env):
    rt, mem = env
    pc, _, _ = _cache(3)
    stats = collections.Counter()
    mem.free = NEED
    mlx_memory.relieve_pressure(pc, None, stats, log=lambda *a: None)
    assert (rt.lim, rt.clears, len(pc.entries), dict(stats)) == (8 * G, 0, 3, {})


def test_relief_evicts_only_unwanted_and_restores_past_hysteresis(env):
    rt, mem = env
    pc, _, keys = _cache(4)
    mem.prefix, mem.held, mem.free = pc, 4, NEED - 2 * G
    stats = collections.Counter()
    run = lambda: mlx_memory.relieve_pressure(pc, lambda: lambda k: k == keys[0], stats, log=lambda *a: None)
    run()
    assert rt.lim == 4 * G and rt.clears == 3 and mlx_memory.CACHE_LIMIT == 4 * G   # one ladder rung per poll (8 -> 4 GiB)
    assert list(pc.entries) == [keys[0], keys[3]]                    # LRU first, the wanted one skipped, stops once recovered
    assert stats["mem_pressure_reliefs"] == 1 and stats["mem_pressure_snaps_evicted"] == 2
    mem.tick()
    mem.free = NEED - 100 * G                                        # still short on the next poll: 4 -> 2 GiB, wanted one still stays
    run()
    assert rt.lim == 2 * G and mlx_memory.CACHE_LIMIT == 2 * G
    assert list(pc.entries) == [keys[0]] and stats["mem_pressure_snaps_evicted"] == 3
    mem.now += mlx_meta.PRESSURE_HOLD_S
    mem.free, mem.prefix = NEED + 4 * G - 1, None                    # above the threshold, inside the hysteresis
    run()
    assert rt.lim == 2 * G
    for want in (4 * G, 8 * G):                                      # one step per hold
        mem.tick()
        mem.free = NEED + 4 * G
        run()
        mem.now += mlx_meta.PRESSURE_HOLD_S
        assert rt.lim == mlx_memory.CACHE_LIMIT == want
    assert not mlx_memory.PRESSURE["on"] and stats["mem_pressure_reliefs"] == 2


def test_cache_recovering_alone_keeps_every_snapshot(env, monkeypatch):
    rt, _ = env
    pc, _, _ = _cache(3)
    readings = iter([NEED - G, NEED + G])
    monkeypatch.setattr(kv_budget, "reclaimable_bytes", lambda: next(readings))
    mlx_memory.relieve_pressure(pc, None, collections.Counter(), log=lambda *a: None)
    assert rt.lim == 4 * G and len(pc.entries) == 3


def test_nothing_raises_the_cache_while_under_pressure(env):
    rt, mem = env
    mlx_memory.apply_cache_after_load(None, log=lambda *a: None, ctx_tokens=262144)
    mem.free = NEED - G
    mlx_memory.relieve_pressure(log=lambda *a: None)
    with mlx_memory.prefill_piece(1000):                             # neither the governor nor the prefill raise
        assert rt.lim == 4 * G
    assert rt.lim == 4 * G
    mem.free = 100 * G
    for _ in range(2):
        mem.now += mlx_meta.PRESSURE_HOLD_S
        mlx_memory.relieve_pressure(log=lambda *a: None)
    assert rt.lim == mlx_memory.CACHE_GOV["cur"] == 8 * G


def test_the_limit_steps_down_one_rung_per_poll(env, monkeypatch):
    rt, mem = env
    rt.cache_bytes = lambda: 1 * G
    mem.free = NEED - G
    mlx_memory.relieve_pressure(log=lambda *a: None)
    assert rt.lim == 4 * G and rt.clears == 1                        # poll 1: 8 -> 4 GiB (no 8 -> 2 cliff)
    mem.tick()
    mlx_memory.relieve_pressure(log=lambda *a: None)
    assert rt.lim == 2 * G and rt.clears == 2                        # poll 2: 4 -> 2 GiB
    mem.tick()
    mlx_memory.relieve_pressure(log=lambda *a: None)
    assert rt.lim == 2 * G and rt.clears == 2                        # poll 3 at floor: cache <= limit -> no blind empty_cache()


def test_empty_cache_gated_at_floor_eliminates_blind_wipes(env):
    rt, mem = env
    held_cache = [1 * G]
    rt.cache_bytes = lambda: held_cache[0]
    pc, _, keys = _cache(1)
    stats = collections.Counter()
    mem.free = NEED - G
    mlx_memory.relieve_pressure(pc, lambda: lambda k: k == keys[0], stats, log=lambda *a: None)   # 8 -> 4
    mem.tick()
    mlx_memory.relieve_pressure(pc, lambda: lambda k: k == keys[0], stats, log=lambda *a: None)   # 4 -> 2
    assert rt.lim == 2 * G and rt.clears == 2 and stats["mem_pressure_reliefs"] == 2
    for _ in range(10):                                              # hovering under threshold at floor with cache <= limit & all snaps wanted
        mem.tick()
        mlx_memory.relieve_pressure(pc, lambda: lambda k: k == keys[0], stats, log=lambda *a: None)
    assert rt.clears == 2 and stats["mem_pressure_reliefs"] == 2     # zero blind 5s wipes
    held_cache[0] = 3 * G                                            # cache_bytes > cur_limit: allowed to empty
    mem.tick()
    mlx_memory.relieve_pressure(pc, lambda: lambda k: k == keys[0], stats, log=lambda *a: None)
    assert rt.clears == 3 and stats["mem_pressure_reliefs"] == 3
    held_cache[0] = 1 * G                                            # cache <= limit, but an unwanted snapshot can be evicted: tries empty_cache first, then evicts
    mem.tick()
    mlx_memory.relieve_pressure(pc, None, stats, log=lambda *a: None)
    assert rt.clears == 5 and stats["mem_pressure_snaps_evicted"] == 1 and stats["mem_pressure_reliefs"] == 4


def test_a_reading_near_the_threshold_neither_oscillates_nor_empties_the_cache(env, monkeypatch):
    """the live trace: the big cache itself takes the machine under the threshold, the floor brings it back over, every few seconds"""
    rt, mem = env
    pc, _, _ = _cache(40)
    changes, logs, stats = [], [], collections.Counter()
    filled = [True]
    monkeypatch.setattr(rt, "empty_cache", lambda: filled.__setitem__(0, False))
    monkeypatch.setattr(kv_budget, "reclaimable_bytes", lambda: NEED + 5 * G - (rt.lim if filled[0] else 0))
    for tick in range(240):                                          # 20 minutes of polls
        filled[0] = True                                             # the work between two polls fills the cache to its limit
        before = rt.lim
        mlx_memory.relieve_pressure(pc, None, stats, log=logs.append)
        if rt.lim != before:
            changes.append((tick, rt.lim // G))
        mem.tick()
    assert len(pc.entries) == 40 and not stats["mem_pressure_snaps_evicted"]
    assert changes == [(0, 4)], changes                              # one step down, and no raise that would bring the pressure back


def test_a_raise_that_brings_the_pressure_back_waits_twice_as_long(env):
    rt, mem = env
    holds = []
    for _ in range(6):
        mem.free = NEED - G
        mlx_memory.relieve_pressure(log=lambda *a: None)
        holds.append(mlx_memory.PRESSURE["hold"])
        mem.free = 100 * G
        while rt.lim < 8 * G:
            mem.tick()
            mlx_memory.relieve_pressure(log=lambda *a: None)
        mem.tick()
    assert holds == [60.0, 120.0, 240.0, 480.0, 600.0, 600.0]


def test_a_lagging_reading_evicts_no_more_than_is_missing(env):
    rt, mem = env
    pc, _, _ = _cache(40)
    mem.free = NEED - 3 * G                                          # never moves within one poll
    stats = collections.Counter()
    mlx_memory.relieve_pressure(pc, None, stats, log=lambda *a: None)
    assert len(pc.entries) == 37 and stats["mem_pressure_snaps_evicted"] == 3


def test_throttle_reads_memory_once_per_period(env):
    _, mem = env
    for _ in range(100):
        mlx_memory.relieve_pressure(log=lambda *a: None)
        mem.now += 0.04
    assert mem.reads == 1
    mem.tick()
    mlx_memory.relieve_pressure(log=lambda *a: None)
    assert mem.reads == 2


class Engine(StepperPrefixMixin):
    memory = mlx_memory

    def __init__(self, pc, queued, lanes=()):
        self.prefix, self.q, self.cv = pc, [SimpleNamespace(ids=p) for p in queued], threading.Condition()
        self.stats, self.log, self.lanes = collections.Counter(), lambda *a: None, lanes

    def _lanes(self):
        return self.lanes

    def _has_device(self):
        return True


def test_engine_spares_lanes_queue_and_incoming(env):
    _, mem = env
    pc, prompts, keys = _cache(4)
    lane = SimpleNamespace(s=SimpleNamespace(ids=prompts[0]), pos=0, nxt=None)
    mem.free = 0
    e = Engine(pc, [prompts[1]], [lane])
    e.relieve_memory_pressure((prompts[2],))
    assert list(pc.entries) == keys[:3] and e.stats["mem_pressure_snaps_evicted"] == 1


def test_wave_asks_at_admission_and_on_both_tick_kinds(monkeypatch):
    asked = []
    wave = object.__new__(mlx_batch.Wave)
    wave.engine = SimpleNamespace(relieve_memory_pressure=lambda incoming=(): asked.append(incoming))
    wave._defer = None
    monkeypatch.setattr(mlx_batch.lane_ops, "admit_lane", lambda host, s: True)
    monkeypatch.setattr(mlx_batch, "BATCH_PREFILL", "0")
    assert wave.admit(SimpleNamespace(ids=[1, 2]))
    assert wave._batch_prefill([], []) is False
    assert wave._compose([]) == []
    assert asked == [([1, 2],), (), ()]
