from kyojin_core.engine import kv_budget as E


def test_scaled_transient_and_snapshot_rules():
    from kyojin_core.engine import kv_budget as KB
    assert KB.scaled_transient(None, 512, 1024, None, False) is None
    assert KB.scaled_transient(None, 512, 1024, 7, False) == 7
    assert KB.scaled_transient(1000, 512, 1024, None, False) == 500
    assert KB.scaled_transient(1000, 512, 1024, 900, False) == 900      # probed plan = floor
    assert KB.scaled_transient(1000, 512, 1024, 900, True) == 500       # static plan: the measure wins
    assert KB.snapshot_budget(100, 10, 20, 10, 20, 1000) == 25          # held = 20 (cache inside the transient) + 10 margin
    assert KB.snapshot_budget(10, 10, 20, 10, 20, 1000) == 0
    assert KB.snapshot_budget(10000, 0, 0, 0, 0, 64) == 64
    assert KB.snapshot_count(2, None) == 8 and KB.snapshot_count(8, None) == 16
    assert KB.snapshot_count(2, 100) == KB.SNAP_ENTRIES               # a byte budget bounds the pool, not a lane-size count


def test_slot_request_and_snapshot_transient():
    from kyojin_core.engine import kv_budget as KB
    assert KB.slot_request("off", True, 4) == 1 and KB.slot_request("auto", False, 4) == 1 and KB.slot_request("auto", True, 1) == 1
    assert KB.slot_request("on", True, None) == (4, 4, True) and KB.slot_request("on", True, 8) == (8, 8, True)
    assert KB.slot_request("auto", True, None) == (None, 4, False) and KB.slot_request("auto", True, 3) == (3, 4, False)
    sc = lambda m: m * 2
    assert KB.snapshot_transient(5, 100, None, None, False, 10, 20, sc) == 10
    assert KB.snapshot_transient(None, 100, 400, 50, False, 10, 20, sc) == 800
    assert KB.snapshot_transient(None, 100, 5000, None, True, 10, 20, sc) == 5000
    assert KB.snapshot_transient(None, 100, None, None, True, 10, 20, sc) == 2000


def test_room_for_states():
    from kyojin_core.engine import ctx_plan as CP
    room, pool, rs = CP.room_for_states(100 << 30, 20 << 30, None, None, False, 1 << 30)
    assert room == 80 << 30 and pool == 0 and rs == (80 << 30) - (1 << 30)
    room, pool, rs = CP.room_for_states(100 << 30, 20 << 30, 50 << 30, 30 << 30, True, 0)
    assert room == 0 + CP.cap_room(80 << 30, 50 << 30, 50 << 30) - 0 and rs == room - pool
    assert CP.room_for_states(None, 5, None, None, True, 7)[0] is None


def test_reclaimable_counts_the_active_file_cache(monkeypatch):
    import sys
    from kyojin_core.engine import kv_budget as KB
    monkeypatch.setattr(sys, "platform", "darwin")
    parts = {"free": 1000 * 16384, "file_cache": 40000 * 16384, "purgeable": 100 * 16384}
    monkeypatch.setattr(KB, "mach_vm_stat", lambda: dict(parts))
    assert KB.reclaimable_parts() == parts and KB.reclaimable_bytes() == 41100 * 16384

    def fail():
        raise OSError("host_statistics64")
    monkeypatch.setattr(KB, "mach_vm_stat", fail)
    assert KB.reclaimable_bytes() is None


def test_slot_margin_floor_and_fraction():
    from kyojin_core.engine import kv_budget as KB
    assert KB.slot_margin(20 * 2 ** 30) == 8 * 2 ** 30
    assert KB.slot_margin(400 * 2 ** 30) == int(400 * 2 ** 30 * KB.SLOT_HEADROOM_FRAC)


def _wave(free, each, n=8, step=0.1, took=0.3):
    """n followers released together on unified memory: (admission times, free bytes at each), asked every `step` s"""
    g, p, now, done = E.GIB, E.BurstPacer(), 0.0, []
    free, each = free * g, each * g
    while len(done) < n:
        if p.hold(free, 4 * g, n - len(done), now):
            now += step
            continue
        before, free, now = free, free - each, now + took
        p.admitted(before, free, now)
        done.append((now, free / g))
    return done


def test_burst_pacer_spaces_large_clones_when_free_memory_is_short():
    done = _wave(23, 2.0)
    assert all(b[0] - a[0] >= E.BURST_WINDOW_S for a, b in zip(done, done[1:5]))   # one per window while the wave does not fit at once
    assert done[-1][0] < 8 * (E.BURST_WINDOW_S + 0.4)                   # and nothing waits forever


def test_burst_pacer_never_waits_with_room_or_small_admissions():
    assert _wave(70, 3.0)[-1][0] < 8 * 0.3 + 1e-6
    assert _wave(5, 0.1)[-1][0] < 8 * 0.3 + 1e-6
