import pytest

from kyojin_core.server.slots import CAP, CAP_SHARED, GIB, _probe_lengths, measure_session, plan_slots


def test_plan_fits_and_caps():
    # 100 GiB free, session = 1 GiB fixed + 1 GiB per 1K tokens, ctx 8K -> 9 GiB each; (100-10)//9 - 1 = 9, capped at 4
    assert plan_slots(100 * GIB, 1 * GIB, 1 * GIB / 1000, 8000) == 4
    assert plan_slots(100 * GIB, 1 * GIB, 1 * GIB / 1000, 8000, cap=16) == 9


def test_shared_memory_cap_is_still_bounded_by_the_fit():
    assert plan_slots(100 * GIB, 1 * GIB, 1 * GIB / 1000, 8000, cap=CAP_SHARED) == CAP_SHARED == 8
    assert plan_slots(56 * GIB, 1 * GIB, 1 * GIB / 1000, 8000, cap=CAP_SHARED) == plan_slots(56 * GIB, 1 * GIB, 1 * GIB / 1000, 8000) == CAP


def test_unknown_accelerator_does_not_share_host_memory(monkeypatch):
    from kyojin_core.engine import runtime_iface

    class Broken:
        def shares_host_memory(self, device=None):
            raise RuntimeError("no device")
    monkeypatch.setattr(runtime_iface, "_all_runtimes", lambda: [Broken()])
    assert runtime_iface.accel_shares_host_memory() is False


def test_plan_tight_memory_keeps_one():
    assert plan_slots(12 * GIB, 1 * GIB, 1 * GIB / 1000, 8000) == 1
    assert plan_slots(None, 1, 1, 100) == 1
    assert plan_slots(100 * GIB, 0, 0, 100) == 1


def test_measure_linear():
    state = {"free": 50 * GIB}
    cost = lambda n: 2 * GIB + n * (GIB / 1000)
    def prefill(n):
        state["free"] -= cost(n); return n
    def close(h): state["free"] += cost(h)
    fixed, slope = measure_session(prefill, close, lambda: state["free"])
    assert abs(fixed - 2 * GIB) < 1e3 and abs(slope - GIB / 1000) < 1
    assert state["free"] == 50 * GIB


def test_measure_ignores_one_time_lazy_alloc():
    # First call permanently materializes 16 GiB of lazy weights; warmup must absorb it so fixed/slope stay exact.
    state = {"free": 60 * GIB, "loaded": False}
    cost = lambda n: 1 * GIB + n * (0.5 * GIB / 1000)
    def prefill(n):
        if not state["loaded"]:
            state["free"] -= 16 * GIB
            state["loaded"] = True
        state["free"] -= cost(n)
        return n
    def close(h):
        state["free"] += cost(h)
    fixed, slope = measure_session(prefill, close, lambda: state["free"])
    assert abs(fixed - 1 * GIB) < 1e3 and abs(slope - 0.5 * GIB / 1000) < 1
    assert state["free"] == 44 * GIB


def test_measure_closes_on_free_exception():
    closed = []
    calls = {"free": 0}
    def prefill(n): return f"h{n}"
    def close(h): closed.append(h)
    def bad_free():
        calls["free"] += 1
        if calls["free"] == 2:
            raise RuntimeError("boom")
        return 50 * GIB
    with pytest.raises(RuntimeError, match="boom"):
        measure_session(prefill, close, bad_free)
    assert closed == ["h1", "h1024"]


def test_probe_lengths():
    assert _probe_lengths(256) is None
    assert _probe_lengths(511) is None
    assert _probe_lengths(512) == (256, 512)
    assert _probe_lengths(1024) == (512, 1024)
    assert _probe_lengths(1536) == (768, 1536)
    assert _probe_lengths(16384) == (1024, 2048)


def test_packed_kv_prefix_snapshot_restore():
    pytest.importorskip("torch")
    from kyojin_core.kv import qc_static
    from kyojin_core.spec.state_iface import restore_prefix, snapshot_prefix

    st = {"kk": object(), "vv": object(), "sk": object(), "sv": object(), "_kvfmt": (4, 4), "n": 128}
    assert qc_static.is_packed(st)
    sn = snapshot_prefix({"kv0": st})
    assert sn == {"kv0": ("n", 128)}
    st["n"] = 256
    assert restore_prefix({"kv0": st}, sn) is True
    assert st["n"] == 128


def test_slot_budget_note_lists_every_term():
    from kyojin_core.engine.kv_budget import plan_slots
    from kyojin_core.server.mlx_meta import slot_budget_note
    free, act, cache, lane, tr = 72 * GIB, 171 * GIB, 16 * GIB, 11 * GIB, int(7.7 * GIB)
    note = slot_budget_note(free, act, cache, lane, lane, tr, 8192)
    assert "usable 48.0" in note and "lane 11.0" in note and "fit K+1 -> 3" in note
    assert plan_slots(4, free, lane, active_bytes=act, ram_bytes=512 * GIB, cache_bytes=cache, pf_chunk=8192, transient=tr) == 3
    assert "n/a" in slot_budget_note(None, 0, 0, None, 0, None, 8192)


def test_transient_two_point_does_not_overscale_fixed_overhead():
    from kyojin_core.server.mlx_meta import probe_need
    d1, d2 = 2 * GIB, int(3.5 * GIB)          # fixed overhead + slope: 1024 rows -> 2.0 GiB, 2048 rows -> 3.5 GiB
    naive = d1 * 4                            # raw_peak(1024) * rows / 1024 at 4096 rows
    need = probe_need(d1, d2, 1024, 4096, safety=1.0)
    assert need < naive and need >= d2


def test_slot_budget_note_uses_planned_transient_not_static_guess():
    from kyojin_core.engine import kv_budget as KB
    from kyojin_core.server.mlx_meta import slot_budget_note
    G = 2 ** 30
    free, act, cache, lane = int(34.7 * G), int(197.9 * G), 2 * G, int(0.3 * G)
    planned = int(5.29 * G)                      # ctx_plan measured prefill peak
    tr = KB.scaled_transient(None, 4096, 4096, planned, False)
    assert tr == planned
    measured = slot_budget_note(free, act, cache, lane, 0, tr, 4096, ram_bytes=256 * G)
    assert "(static guess)" not in measured and "transient 5.3" in measured and "usable 21.4" in measured and "margin 8.0" in measured
    static = slot_budget_note(free, act, cache, lane, 0, KB.scaled_transient(None, 4096, 4096, None, False), 4096, ram_bytes=256 * G)
    assert "(static guess)" in static and "usable -" in static


@pytest.mark.parametrize("model_gib, want", [(4.0, 1), (0.5, CAP)])
def test_auto_slots_never_counts_a_session_below_the_state_model(monkeypatch, model_gib, want):
    # a probe whose second length reuses the first one's buffers reads an 8x low slope: 4 slots, then each KV sized at the full context ran out of memory
    from types import SimpleNamespace as NS

    from kyojin_core.engine import ctx_plan
    from kyojin_core.graph import sessions
    from kyojin_core.server import slots

    monkeypatch.setattr(sessions, "SessionPool", lambda *a, **k: NS(sess={}))
    monkeypatch.setattr(slots, "measure_session", lambda *a, **k: (0.16 * GIB, 8192.0))
    monkeypatch.setattr(slots, "free_bytes", lambda device=None: int(8.4 * GIB))
    monkeypatch.setattr(slots.runtime_iface, "accel_shares_host_memory", lambda dev: False)   # CAP on any machine that runs the test
    monkeypatch.setattr(ctx_plan, "served_bytes", lambda *a, **k: int(model_gib * GIB))
    pk = NS(backend=NS(dev=None), graph=NS(states={}), weights=None, new_state=None)
    assert slots.auto_slots(pk, 65536, log=lambda m: None) == want
