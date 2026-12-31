# SPDX-License-Identifier: MIT
"""CPU unit tests for m284 generic spec policy and admission/park fixes."""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from kyojin_core.engine import host_park as HP
from kyojin_core.spec.policy import AdaptGate, BatchLength


# ------------------------------------------------------------------ 1. BatchLength
def test_batch_length_does_not_jump_over_unmeasured_middle_length():
    """With fixed verify overhead, linear interpolation underprices k=3 between v[1] and v[16];
    pick() must probe k=7 first and never skip straight to k=3."""
    b = BatchLength(15, warm=2)
    for _ in range(2):
        b.timed(15, 60.0)
        for _ in range(8):
            b.took(15, 8)
    assert b.cost.cm == 0.0
    assert b.pick(25.0) in (15, 7)


def test_batch_length_weak_prior_and_unvisited_tail_avoid_collapse():
    """Even after only 2 rounds and with cap(3, 8)=7 leaving pos[7..14] unvisited, E(15) stays competitive
    instead of being crushed by compounding prior=0.5."""
    b = BatchLength(15, warm=2)
    for _ in range(2):
        b.timed(15, 60.0)
        for _ in range(8):
            b.took(15, 6)
    rates = b._rates()
    assert len(rates) == 15
    assert all(r > 0.7 for r in rates[:6])
    b2 = BatchLength(15, warm=2)
    for _ in range(4):
        b2.took(3, 3)
    tail_rates = b2._rates()
    assert tail_rates[3:] == [pytest.approx(tail_rates[2])] * 12
    assert tail_rates[-1] > 0.9


def test_batch_length_cm_zero_never_shifts_unmeasured_kmax_upward():
    """Repeated slow observations at k=3 must never push v[16] upward via cm=0.5."""
    b = BatchLength(15, warm=2)
    b.timed(15, 60.0)
    b.timed(15, 60.0)
    v16_before = b.cost.v[16]
    for ms in (30.0, 35.0, 40.0, 45.0, 50.0):
        b.timed(3, ms)
    assert b.cost.v[16] == pytest.approx(v16_before)


def test_batch_length_reprobes_upper_length_respecting_fits_and_capture():
    """Re-probe respects fits(kmax) and only marks last_probe once kmax is actually timed (not captured)."""
    assert BatchLength.RETRY == 128
    b = BatchLength(15, warm=2)
    b.reach = 15                                                      # it had climbed to the full depth
    for _ in range(2):
        b.timed(15, 100.0)
        b.timed(7, 60.0)
        b.timed(3, 30.0)
    for _ in range(4):
        b.took(15, 2)
    assert b.shorten(15) and b.top == 7
    assert b.shorten(7) and b.top == 3
    until = b.until
    while b.rounds < until:
        b.timed(3, 30.0)
    # If kmax does not fit, pick() must not force it
    assert b.pick(20.0, fits=lambda k: k != 15) == 3
    assert b.top == 15 and b.until == 0
    # Once settled on k=3, periodic re-probe triggers only when kmax fits and stays due until timed()
    while b.rounds - b.last_probe < 2 * BatchLength.RETRY:
        b.timed(3, 30.0)
    assert b.pick(20.0, fits=lambda k: k != 15) == 3
    assert b.pick(20.0, fits=lambda k: True) == 15
    before = b.last_probe
    # Un-timed capture round does not consume last_probe
    assert b.pick(20.0, fits=lambda k: True) == 15
    assert b.last_probe == before
    b.timed(15, 100.0)
    assert b.last_probe == b.rounds


def test_batch_length_shorten_uses_rates_with_tail_inheritance():
    """shorten() at the shortest length ranks candidates with _rates(), not raw compounding prior=0.5."""
    b = BatchLength(15, warm=2)
    b.reach = 15                                                      # it had climbed to the full depth
    for _ in range(2):
        b.timed(15, 120.0)
        b.timed(7, 90.0)
        b.timed(3, 70.0)
    for _ in range(6):
        b.took(3, 3)                                                  # pos[3..14] unvisited -> _rates() inherits ~0.95
    assert not b.shorten(3)
    assert b.top == 15


def test_lane_store_uses_larger_warm_for_large_kmax():
    """Verify TorchLaneStore scales warm for kmax >= 8."""
    pytest.importorskip("torch")
    from kyojin_core.backends.lane_store_torch import TorchLaneStore

    g = AdaptGate()
    for _ in range(3):
        g.ran(2, 0.025)
    dr = NS(depth=15, slot_head=True, pending=lambda: None)
    dec = [NS(sid=0, dr=dr, pick=None, nxt=1), NS(sid=1, dr=dr, pick=None, nxt=2)]
    ex = NS(state={}, be=NS(dev="cpu"))
    pool = NS(
        sess={0: {"ex": ex, "pos": 1}, 1: {"ex": ex, "pos": 1}},
        spec_head=(lambda: None, ("h",)),
        be=NS(dev="cpu"),
        _batch_spec_ok=lambda: True,
    )
    bs = {"sids": (0, 1), "execs": [ex, ex], "drs": [dr, dr], "bp": object(), "bd": NS(gf=NS(seen=9, warm=0)), "last": None, "hl": None, "vg": NS(graphs={})}
    host = NS(
        pool=pool,
        stats={},
        _bs=bs,
        _bs_no_fit=None,
        _bs_built=(0, 1),
        _bs_wait=(None, 0),
        _bs_len={},
        _bs_gates={"adapt": g},
        _plain_rt={2: [3, 25.0]},
        _round_from=lambda _d: 0.0,
        _past_spec_bound=lambda _d, _m: False,
        _draft_rows_reclaimed=lambda _c, _w: None,
        _arena_bs=lambda *a: bs,
    )
    assert TorchLaneStore(host).spec_plan(dec) is None
    assert (2, 15) in host._bs_len and host._bs_len[(2, 15)].warm == 4


# ------------------------------------------------------------------ 2. AdaptGate
def test_adapt_gate_warmup_protects_drafters_and_is_bounded():
    """Eager/capture warmup (steady=False) does not drop drafters or burn bank initially,
    yet permanently-unsteady rounds eventually release drafters after UNSTEADY_MAX."""
    g = AdaptGate(clock=lambda: 0.0)
    assert g.keeps(4)
    assert g.skip(4)
    for _ in range(5):
        g.ran(4, 0.8, steady=False)
        assert g.keeps(4)
    assert g.ad[4].get("bank", 0.0) == 0.0
    assert g.held == 0.0
    # Two slow steady rounds (t_plain still None until round 3) still keep drafters
    for _ in range(2):
        g.ran(4, 0.7, steady=True)
        assert g.keeps(4)
    # 3rd steady round measures t_plain and opens the probe
    g.ran(4, 0.7, steady=True)
    assert g.ad[4]["t_plain"] == pytest.approx(0.7)
    assert g.open(4) and g.keeps(4) and not g.skip(4)
    # If capture never finishes (steady=False forever), keeps() releases after UNSTEADY_MAX
    h = AdaptGate(clock=lambda: 0.0)
    h.skip(4)
    for _ in range(h.UNSTEADY_MAX - 1):
        h.ran(4, 0.8, steady=False)
        assert h.keeps(4)
    h.ran(4, 0.8, steady=False)
    assert not h.keeps(4)


def test_forget_costs_resets_bs_built_no_fit_and_wait():
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine

    eng = object.__new__(BatchGraphEngine)
    eng.rate2u, eng._plain_rt, eng._bs_adapt, eng._bs_adapt_sampled, eng._bs_len = {"a": 1}, {2: [1, 1.0]}, {2: {}}, {2: {}}, {(2, 3): object()}
    eng._bs_built, eng._bs_no_fit, eng._bs_wait = (0, 1), (0, 1), ((0, 1), 3)
    eng._forget_costs()
    assert eng._bs_built is None and eng._bs_no_fit is None and eng._bs_wait == (None, 0)
    assert not eng.rate2u and not eng._plain_rt and not eng._bs_adapt and not eng._bs_adapt_sampled and not eng._bs_len


# ------------------------------------------------------------------ 3. HostPark + horizon + _kv_token_budget
def test_host_park_discrete_floor_cap_and_unified_floor(monkeypatch):
    """On a 128 GiB host: discrete GPU caps floor at 6 GiB (not 16 GiB), unified keeps total // 8 (16 GiB)."""
    from kyojin_core.graph import sessions

    gib = 1 << 30
    monkeypatch.setattr(sessions, "_host_mem", lambda: (20 * gib, 128 * gib))
    assert HP._ram_free(unified=False) == 14 * gib
    assert HP._ram_free(unified=True) == 4 * gib
    monkeypatch.setattr(sessions, "_host_mem", lambda: (10 * gib, 32 * gib))
    assert HP._ram_free(unified=False) == 6 * gib
    assert HP._ram_free(unified=True) == 6 * gib


def test_host_park_auto_detect_discrete_vs_unified(monkeypatch):
    from kyojin_core.engine import runtime_iface
    from kyojin_core.graph import sessions

    gib = 1 << 30
    monkeypatch.setattr(sessions, "_host_mem", lambda: (20 * gib, 128 * gib))
    monkeypatch.setattr(runtime_iface, "get_runtime", lambda _k: NS(accel=lambda: True, shares_host_memory=lambda: False))
    assert HP._ram_free() == 14 * gib
    monkeypatch.setattr(runtime_iface, "get_runtime", lambda _k: NS(accel=lambda: True, shares_host_memory=lambda: True))
    assert HP._ram_free() == 4 * gib


def test_host_park_not_kept_logs_avail_total_floor_and_skips_for_custom_free(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.graph import sessions

    gib = 1 << 30
    monkeypatch.setattr(sessions, "_host_mem", lambda: (7 * gib, 128 * gib))
    said = []
    park = HP.HostPark(log=said.append, unified=False)
    kk = torch.zeros(1, 2048, 512 * 384, dtype=torch.float16)
    state = {"kv0": {"k": kk, "n": 2048, "_latent": 1}}
    ids = list(range(2048))
    sess = {"ex": NS(state=state, rope_delta=0), "psnap": (ids, {"kv0": ("n", 2048)}), "pos": 2048}
    assert not park.save(sess, ids, [99], keep=4, least=128)
    assert len(said) == 1
    assert "avail 7168 / total 131072 / floor 6144 MiB" in said[0]
    # Custom free= callback never calls _host_mem for diagnostics
    called = []
    monkeypatch.setattr(sessions, "_host_mem", lambda: called.append(1) or (7 * gib, 128 * gib))
    said2 = []
    park2 = HP.HostPark(log=said2.append, free=lambda: 1 << 20)
    assert not park2.save(sess, ids, [99], keep=4, least=128)
    assert called == [] and "avail" not in said2[0]


def test_batch_engine_dynamic_admit_horizon():
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine

    eng = object.__new__(BatchGraphEngine)
    eng.rates = {}
    assert eng._admit_horizon() == 4096
    eng.rates = {"gen": 100.0}
    assert eng._admit_horizon() == 512
    eng.rates = {"gen": 800.0}
    assert eng._admit_horizon() == 1200
    eng.rates = {"gen": 10000.0}
    assert eng._admit_horizon() == 8192


def test_batch_engine_dynamic_kv_token_budget(monkeypatch):
    torch = pytest.importorskip("torch")
    import kyojin_core.server.batch_engine as BE
    import kyojin_core.server.fit as fit_mod

    gib = 1 << 30
    eng = object.__new__(BE.BatchGraphEngine)
    eng.kv_room_bytes = 2 * gib
    eng.kv_per_token_bytes = 1024.0
    eng.pool = NS(sess={1: {"ex": NS(state={"kv": {"n": 1024}})}, 2: {"ex": NS(state={"kv": {"n": 512}})}})
    free = {"b": 1 * gib}
    monkeypatch.setattr(BE, "_rt", lambda: NS(accel=lambda: True))
    monkeypatch.setattr(BE._caps, "alloc_free_bytes", lambda *a: free["b"])
    monkeypatch.setattr(fit_mod, "kv_row_bytes", lambda st: (2048.0 if "pkv" in st else 0.0) + (1024.0 if "kv" in st else 0.0))
    monkeypatch.setattr(fit_mod, "kv_rows_held", lambda st: max(st.get("pkv", {}).get("n", 0), st.get("kv", {}).get("n", 0)))
    assert eng._kv_token_budget() == int((free["b"] + 1536 * 1024 - (512 << 20)) / 1024.0)
    free["b"] = 3 * gib
    assert eng._kv_token_budget() == int((free["b"] + 1536 * 1024 - (512 << 20)) / 1024.0)
    # Real-shaped SlotArena: a packed KV is the session's own store (the arena holds its address row), so it is counted per session, never twice
    eng.pool.__dict__["_arena"] = NS(off_why=None, t={"kv": {"pad": torch.zeros(1)}}, stores={"kv": {}}, fixed=(), names={"kv": "attn_gqa"},
                                     nbytes=lambda: {"attn_gqa": 2})
    free["b"] = 1 * gib
    assert eng._kv_token_budget() == int((free["b"] + 1536 * 1024 - (512 << 20)) / 1024.0)
