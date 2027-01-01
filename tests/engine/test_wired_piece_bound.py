"""The wired-memory bound of a prompt piece (engine/cache_policy, engine/startup.bounded_chunk, backends/mlx_memory.prefill_cache_scope): the figures
of a 256 GB machine holding 198 GiB of weights. CPU only: fake runtime, fake readings."""
import pytest

from kyojin_core.backends import mlx_memory
from kyojin_core.engine import cache_policy, runtime_iface as RI, startup
from kyojin_core.server import mlx_meta

G = 2 ** 30
CEILING = int(mlx_meta.WIRED_CAP_FRAC * 256 * G)


@pytest.fixture(autouse=True)
def _no_earlier_records(monkeypatch):
    """every case starts on a process that has measured nothing: whatever an earlier test, or a module fixture, left in mlx_memory is not read"""
    for name, fresh in (("CACHE_GOV", {}), ("CACHE_INFO", {}), ("PRESSURE", {"on": False}), ("PIECE", [0, 0]), ("PROBE", [0, 0, 0]),
                        ("HOT", [False]), ("BESIDE", []), ("BASELINE", [None])):
        monkeypatch.setattr(mlx_memory, name, fresh)


def test_room_limit_keeps_the_limit_when_it_fits():
    assert cache_policy.wired_room_limit(8 * G, 8 * G, 100 * G, CEILING, 3 * G, 4 * G) == 8 * G


def test_room_limit_bounds_to_what_is_left_and_stops_at_the_floor():
    got = cache_policy.wired_room_limit(8 * G, 8 * G, int(230.5 * G), CEILING, int(3.28 * G), 4 * G)
    assert got == CEILING - (int(230.5 * G) - 8 * G) - int(3.28 * G) and 4 * G < got < 8 * G
    assert int(230.5 * G) - 8 * G + got + int(3.28 * G) <= CEILING < 234 * G
    assert cache_policy.wired_room_limit(8 * G, 8 * G, 240 * G, CEILING, 3 * G, 4 * G) == 4 * G
    assert cache_policy.wired_room_limit(2 * G, 2 * G, 240 * G, CEILING, 3 * G, 4 * G) == 2 * G      # the floor never raises a smaller limit


def test_piece_growth_scales_the_measured_piece():
    measured = (8 * G, 8192)
    assert cache_policy.piece_growth(4096, measured, 2 << 20) == 4 * G
    assert cache_policy.piece_growth(20000, measured, 2 << 20) == 8 * G
    assert cache_policy.piece_growth(2, measured, 2 << 20) == G
    assert cache_policy.piece_growth(4096, (0, 0), 2 << 20) == 4096 * (2 << 20)


def test_bounded_chunk_halves_only_over_the_floor():
    deltas = (2 * G, 4 * G)                                             # 1024 / 2048 rows
    need = startup.probe_need(*deltas, 1024, 8192)
    assert startup.bounded_chunk(8192, need, deltas, 1024, None, 4096) == (8192, need)
    assert startup.bounded_chunk(8192, need, deltas, 1024, 100 * G, 4096) == (8192, need)
    assert startup.bounded_chunk(8192, need, deltas, 1024, G, 4096) == (4096, startup.probe_need(*deltas, 1024, 4096))
    assert startup.bounded_chunk(2048, need, deltas, 1024, G, 4096) == (2048, need)


class Rt:
    def __init__(self, cache):
        self.limit, self.cache, self.limits = None, cache, []

    def set_cache_limit(self, n):
        self.limits.append(n)
        old, self.limit = self.limit, n
        return old

    def cache_bytes(self):
        return self.cache

    def empty_cache(self, *a, **k):
        self.cache = 0


@pytest.fixture
def machine(monkeypatch):
    rt = Rt(8 * G)
    monkeypatch.setitem(RI._REGISTRY, "mlx", rt)
    monkeypatch.setattr(mlx_memory, "CACHE_LIMIT", 8 * G)
    monkeypatch.setattr(mlx_memory, "PRESSURE", {"on": False})
    monkeypatch.setattr(mlx_memory, "PIECE", [int(6.56 * G), 8192])
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 256 * G)
    monkeypatch.setattr(mlx_memory, "system_memory_budget", lambda mx=None: 243 * G)
    monkeypatch.setattr(mlx_memory, "CACHE_INFO", {})

    def wired(gib):
        monkeypatch.setattr(mlx_memory.KB, "wired_bytes", lambda: None if gib is None else int(gib * G))
    return rt, wired


def test_scope_bounds_a_piece_and_restores_without_emptying(machine):
    rt, wired = machine
    wired(230.5)
    with mlx_memory.prefill_cache_scope(object(), 8192, 8192) as sc:
        assert sc.bounded and 4 * G <= rt.limit < 8 * G
    assert rt.limit == 8 * G and rt.cache == 8 * G                      # a bounded piece gives the limit back and keeps its buffers
    assert mlx_memory.CACHE_INFO["wired_bounded_pieces"] == 1


@pytest.mark.parametrize("gib", [150, None])
def test_scope_leaves_the_limit_when_there_is_room(machine, gib):
    rt, wired = machine
    wired(gib)
    mlx_memory.CACHE_LIMIT = 8 * G
    with mlx_memory.prefill_cache_scope(object(), 8192, 8192) as sc:
        assert not sc.bounded
    assert rt.limits == []


class Device(Rt):
    """a runtime that also reads what its arrays hold"""

    def __init__(self, cache, active):
        super().__init__(cache)
        self.active = active

    def active_bytes(self):
        return self.active


@pytest.fixture
def heavy(monkeypatch):
    """198 GiB of weights on 256 GB, the probe's two pieces (+2.4 / +2.9 GiB), a 2 GiB idle cache"""
    rt = Device(2 * G, 198 * G)
    monkeypatch.setitem(RI._REGISTRY, "mlx", rt)
    monkeypatch.setattr(mlx_memory, "CACHE_LIMIT", 2 * G)
    monkeypatch.setattr(mlx_memory, "PIECE", [0, 0])
    monkeypatch.setattr(mlx_memory, "PROBE", [1024, int(2.4 * G), int(2.92 * G)])
    monkeypatch.setattr(mlx_memory, "BESIDE", [])
    monkeypatch.setattr(mlx_memory, "BASELINE", [None])
    monkeypatch.setattr(mlx_memory, "HOT", [False])
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 256 * G)
    monkeypatch.setattr(mlx_memory, "system_memory_budget", lambda mx=None: 243 * G)

    def wired(gib):
        monkeypatch.setattr(mlx_memory.KB, "wired_bytes", lambda: None if gib is None else int(gib * G))
    return rt, wired


@pytest.mark.parametrize("gib, rows", [(231.0, 2048), (234.0, 1024), (240.0, 1024), (210.0, 4096), (None, 4096)])
def test_piece_rows_takes_the_longest_pass_that_fits(heavy, gib, rows):
    heavy[1](gib)
    assert mlx_memory.piece_rows(4096) == rows
    assert mlx_memory.piece_rows(512) == 512                            # never cut under the floor, nor raised to it


def test_wired_left_by_dropped_buffers_does_not_count_twice(heavy):
    rt, wired = heavy
    wired(231.0)
    assert mlx_memory.piece_rows(4096) == 2048
    rt.cache = 0                                                        # the allocator dropped its cache, the wired reading has not followed
    assert mlx_memory.piece_rows(4096) == 2048
    assert mlx_memory.wired_held_bytes() == 229 * G


def test_scope_clears_a_stale_cache_only_when_it_is_in_the_way(heavy, monkeypatch):
    rt, wired = heavy
    wired(232.5)
    monkeypatch.setattr(mlx_memory, "PRESSURE", {"on": False})
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 10 * G)
    with mlx_memory.prefill_cache_scope(object(), 2048, 2048):
        assert rt.cache == 0                                            # decode buffers beside a piece that would not fit with them
    rt.cache = 2 * G
    with mlx_memory.prefill_cache_scope(object(), 4096, 2048):
        assert rt.cache == 2 * G                                        # the next piece takes the last one's buffers again
    mlx_memory.other_work_ran()
    with mlx_memory.prefill_cache_scope(object(), 6144, 2048):
        assert rt.cache == 0
    assert rt.limits == []                                              # no raise without room, and never under the idle limit


def test_plans_of_weights_that_fill_the_machine_do_not_read_the_free_memory(heavy, monkeypatch):
    rt, wired = heavy
    wired(231.0)
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 7 * G)
    assert mlx_memory.plan_free_bytes() == (243 - 229) * G
    assert mlx_memory.plan_piece(4096, 6 * G) == (1024, int(int(2.4 * G) * startup.CHUNK_PROBE_SAFETY))
    assert mlx_memory.state_room_bytes() == int(mlx_meta.WIRED_PEAK_FRAC * 256 * G) - 229 * G
    mlx_memory.BESIDE.clear()
    wired(236.0)
    assert mlx_memory.state_room_bytes() == 4 * G                       # never under half the plan's margin
    mlx_memory.BESIDE.clear()
    wired(231.0)
    rt.active = 50 * G                                                  # light weights: the free reading, the piece as asked
    assert mlx_memory.plan_free_bytes() == 7 * G
    assert mlx_memory.plan_piece(4096, 6 * G) == (4096, 6 * G)
    assert mlx_memory.state_room_bytes() == 0


def test_lane_room_holds_the_slot_count(monkeypatch):
    def slots(lane_room, lane):
        return startup.plan_batch(mode="auto", can_batch=True, req=8, measured=True, free=12 * G, active=198 * G, cache=2 * G, ram=256 * G,
                                  lane_bytes=lane, state_bytes=0, budget=243 * G, pf_rows=1024, full_rows=4096, pf_plan=int(2.8 * G),
                                  pf_static=False, explicit_piece=1024, measure=lambda rows: None, log=lambda s: None, lane_room=lane_room).slots
    assert slots(0, int(0.3 * G)) < 8 and slots(4 * G, int(0.3 * G)) == 8
    assert slots(4 * G, 2 * G) == slots(0, 2 * G)                       # large lanes keep the plan of the free reading


def test_shared_max_cap_keeps_8_only_when_three_quarters_of_snapshot_budget_remains():
    def run(free_gb, active_gb, lane_gb, req=None, lane_room_gb=0):
        return startup.plan_batch(mode="auto", can_batch=True, req=req, measured=True, free=int(free_gb * G), active=int(active_gb * G),
                                  cache=0, ram=256 * G, lane_bytes=int(lane_gb * G), state_bytes=0, budget=243 * G, pf_rows=1024,
                                  full_rows=4096, pf_plan=int(2.5 * G), pf_static=False, explicit_piece=1024, measure=lambda rows: None,
                                  log=lambda s: None, max_cap=startup.CAP_SHARED, lane_room=int(lane_room_gb * G))
    # DS4.1-like (heavy weights, tiny MLA lanes): 8 slots leaves >= 75% of 4-slot snapshot budget -> keeps 8
    p_ds = run(18, 210, 0.15, lane_room_gb=4)
    assert p_ds.slots == 8
    # 180 GiB weights, 3 GiB lanes: 8 slots cuts snapshot budget well below 75% of 4-slot -> capped at 4
    p_mid = run(60, 180, 3.0)
    assert p_mid.slots == 4
    # 95 GiB weights, 12 GiB lanes: 8 slots cuts snapshot budget to ~27% -> capped at 4
    p_big = run(148, 95, 12.0)
    assert p_big.slots == 4
    # Qwen 27B-like (light weights, huge free RAM): both 4 and 8 cap snapshot at 64 GiB -> keeps 8
    p_q27 = run(200, 20, 2.0)
    assert p_q27.slots == 8 and p_q27.snap_budget == startup.SNAP_CAP
    # explicit --slots 8 bypasses the auto guard when RAM fits
    assert run(60, 180, 3.0, req=8).slots == 8


def test_plans_add_the_arrays_to_what_was_wired_before_the_load(heavy, monkeypatch):
    """the wired reading right after a load moves by GiBs from start to start; the baseline taken before the load and the arrays do not"""
    rt, wired = heavy

    class Mx:
        get_active_memory, get_cache_memory = staticmethod(lambda: 0), staticmethod(lambda: 0)
    wired(30.0)
    mlx_memory.note_wired_baseline(Mx)
    wired(5.0)
    mlx_memory.note_wired_baseline(Mx)                                  # the first reading stays
    for reading in (222.0, 228.0, 233.0):
        mlx_memory.BESIDE.clear()
        wired(reading)
        assert mlx_memory.plan_held_bytes() == 228 * G and mlx_memory.plan_free_bytes() == 15 * G
        assert mlx_memory.wired_idle_limit(8 * G) == mlx_meta.LOAD_CACHE_BYTES   # no room beside the weights: the same floor at every reading


def test_the_system_limit_bounds_the_plans_when_none_is_set(monkeypatch):
    """iogpu.wired_limit_mb = 0 (a Mac nobody tuned): the device's own limit counts, not the whole RAM"""
    import sys
    import types
    rt = Device(2 * G, 84 * G)
    rt.device_info = lambda: {"max_recommended_working_set_size": 96 * G}
    monkeypatch.setitem(RI._REGISTRY, "mlx", rt)
    monkeypatch.setitem(sys.modules, "mlx.core", types.ModuleType("mlx.core"))
    monkeypatch.setattr(mlx_memory, "_sysctl", lambda key: "0")          # not subprocess.run: the real answer may be cached already, and this one must not stay
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 128 * G)
    monkeypatch.setattr(mlx_memory.KB, "physical_ram_bytes", lambda: 128 * G)
    monkeypatch.setattr(mlx_memory.KB, "wired_bytes", lambda: 91 * G)
    monkeypatch.setattr(mlx_memory, "BASELINE", [5 * G])
    assert mlx_memory.wired_peak_bytes() == 96 * G - mlx_meta.WIRED_LIMIT_MARGIN_BYTES
    assert mlx_memory.plan_free_bytes() == 7 * G and mlx_memory.state_room_bytes() == 4 * G
    rt.active = 90 * G                                                  # 1 GiB left under the limit: no more is promised
    assert mlx_memory.state_room_bytes() == G
