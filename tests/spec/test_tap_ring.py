"""The host tap ring of a lane (spec/tap_ring): one contiguous run of absolute positions; rewind truncates, close / restore / prefill clear;
a head that does not need it costs nothing; a refilled cold head holds the rows before the resume. CPU."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.sessions import SessionPool, _reset_sess  # noqa: E402
from kyojin_core.spec import tap_ring  # noqa: E402
from kyojin_core.backends.torch_tap_ring import TapRing  # noqa: E402
from kyojin_core.spec.tap_ring import needs_taps  # noqa: E402
from tests.spec.test_graph_mtp_resume import Toy  # noqa: E402
from tests.spec.test_spec_cold_resume import world  # noqa: E402,F401
from tests.spec.test_spec_controller import plain  # noqa: E402


def rows(a, b):
    return torch.arange(a, b, dtype=torch.float32).reshape(-1, 1)


def held(r, pos):
    got = r.tail(pos, "cpu")
    return None if got is None else got[:, 0].int().tolist()


def test_contiguous_suffix_wraps_and_stops_at_the_next_row_to_read():
    r = TapRing(8)
    for p in range(100, 113):
        r.put(p, rows(p, p + 1))
    assert held(r, 113) == list(range(105, 113))
    assert held(r, 112) is None and held(r, 114) is None


def test_a_gap_starts_a_new_run():
    r = TapRing(8)
    r.put(10, rows(10, 14))
    r.put(20, rows(20, 22))
    assert held(r, 22) == [20, 21]


def test_one_write_longer_than_the_ring_keeps_its_last_rows():
    r = TapRing(8)
    r.put(3, rows(3, 30))
    assert held(r, 30) == list(range(22, 30))


def test_rewind_truncates_and_the_run_goes_on():
    r = TapRing(8)
    r.put(0, rows(0, 6))
    r.truncate(4)
    assert held(r, 4) == [0, 1, 2, 3] and held(r, 6) is None
    r.put(4, rows(4, 5))
    assert held(r, 5) == [0, 1, 2, 3, 4]
    r.truncate(0)
    assert held(r, 0) is None


def test_overwriting_in_place_drops_the_rows_past_it():
    r = TapRing(8)
    r.put(0, rows(0, 6))
    r.put(3, rows(3, 4))
    assert held(r, 4) == [0, 1, 2, 3] and held(r, 6) is None


def _pool(ring_rows):
    pool = SessionPool.__new__(SessionPool)
    pool.ring_rows, pool._last_taps, pool.max_ctx = ring_rows, {}, 100
    pool.sess = {i: {"ex": SimpleNamespace(state={}, be=SimpleNamespace(dev="cpu")), "pos": 10} for i in (0, 1)}
    return pool


def test_plain_rounds_fill_each_sessions_ring_and_reset_clears_it():
    pool = _pool(8)
    for p in (10, 11):
        pool._fed([0, 1], [1, 1], {}, [rows(p, p + 1), rows(100 + p, 101 + p)])
    assert pool.tap_tail(0, 12)[:, 0].tolist() == [10, 11]
    assert pool.tap_tail(1, 12)[:, 0].tolist() == [110, 111]
    _reset_sess(pool.sess[0])
    assert pool.tap_tail(0, 0) is None


def test_prefix_reuse_clears_the_ring():
    pool = _pool(8)
    pool._fed([0], [1], {}, [rows(10, 11)])
    pool._spec_mark_fallback = lambda sid, ids, n: n
    ring = pool.sess[0]["ring"]
    pool.reuse_prefix(0, [1] * 12, [1] * 11)
    assert pool.sess[0]["ring"] is ring and pool.tap_tail(0, 11) is None       # emptied, the buffer stays


def test_no_capability_allocates_and_copies_nothing():
    pool = _pool(0)
    pool._fed([0], [1], {}, [rows(10, 11)])
    assert "ring" not in pool.sess[0] and pool.tap_tail(0, 11) is None
    cold = SimpleNamespace(cold_resume=lambda ids, base: None)
    assert needs_taps(SimpleNamespace(taps=["h"], dr=cold))
    assert not needs_taps(SimpleNamespace(taps=[], dr=cold))
    assert not needs_taps(SimpleNamespace(taps=["h"], dr=SimpleNamespace()))
    assert not needs_taps(SimpleNamespace(taps=["h"], dr=SimpleNamespace(cold_resume=cold.cold_resume, resumes_cold=True)))


def test_kept_rows_refill_the_head_in_the_frame_they_start(world):
    ex, mk = world
    gs = mk(Toy())
    prompt = [(5 * i + 1) % 61 for i in range(30)]
    hist = prompt + plain(prompt, 1)
    p = len(hist) - 1
    tail = torch.tensor([[float((hist[j] * 3 + j) % 13)] for j in range(p - 12, p)])
    assert gs.resume(hist, 48, fed=False, tail=lambda: tail) == plain(prompt, 48)
    hb, kv, n = gs._hb, gs.dr.ex.state["kv"], gs.dr.mv
    seen = hist[:-1] + plain(prompt, 48)
    assert hb == gs.dr.hb == p - 12 and n > 12 and min(ex.p0) == p
    assert kv["kk"][0, :n, 0].tolist() == [float(t) for t in seen[hb:hb + n]]
    assert kv["vv"][0, :n, 0].tolist() == [0.0] + [float((seen[j] * 3 + j) % 13) for j in range(hb, hb + n - 1)]


ROW_STATES = {"ex": SimpleNamespace(state={}, be=SimpleNamespace(dev="cpu")), "pos": 10}


def _filled(n=2):
    """a pool whose sessions hold the rows 10 .. 13 (row value = its position)"""
    pool = _pool(8)
    pool.sess = {i: {**ROW_STATES, "logits": None} for i in range(n)}
    pool._fed(list(range(n)), [4] * n, {}, [rows(10, 14)] * n)
    return pool


def _emptied(pool, sid):
    """back to the old end without a tapped row: nothing may come out"""
    pool.sess[sid]["pos"] = 14
    return pool.tap_tail(sid, 14) is None


def test_reset_in_place_empties_the_ring():
    from kyojin_core.server.batch_slots import BatchSlotsMixin
    pool = _filled()
    ring = pool.sess[0]["ring"]
    BatchSlotsMixin._reset_in_place(SimpleNamespace(pool=pool, sid=0, prefix=SimpleNamespace(forget=lambda sid: None)))
    pool._fed([0], [14], {})                                           # a non-tap advance to the old end
    assert pool.sess[0]["ring"] is ring and pool.tap_tail(0, 14) is None


def test_disk_restore_empties_the_ring(monkeypatch):
    from kyojin_core.engine import kv_disk_adapters as K
    from kyojin_core.spec import state_iface as SI
    monkeypatch.setattr(SI, "mark_prefix", lambda sess, ids: None)
    pool = _filled()
    assert K.torch_restore(pool.sess[0], {}, [1] * 14, 14)
    assert _emptied(pool, 0) and pool.tap_tail(1, 14) is not None


@pytest.mark.parametrize("tapped", [False, True])
def test_step_mixed_into_an_old_range_never_mixes_old_and_new_rows(monkeypatch, tapped):
    from kyojin_core.graph import sessions

    class Rounds:
        def __init__(self, pool):
            pass

        def batch_prefill(self, lanes, parts, **kw):
            return None, [rows(500, 500 + len(p)) for p in parts] if tapped else None

    monkeypatch.setattr(sessions, "SessionRounds", Rounds)
    monkeypatch.setattr(sessions, "SessionLane", lambda s: SimpleNamespace(n=s["pos"]))
    pool = _filled(1)
    pool.framework, pool.g = "torch", SimpleNamespace(config={})
    pool.sess[0]["pos"] = 11                                           # a jump into the kept range
    pool.step_mixed([(0, [1, 2, 3], False)])
    got = pool.tap_tail(0, 14)
    if tapped:
        assert got[:, 0].tolist() == [10, 500, 501, 502]               # row 10 is still this session's; 11 .. 13 are the new ones
    else:
        assert got is None


def test_after_a_four_lane_spec_round_the_ring_resumes_at_exact_positions():
    pool = _filled(4)
    emitted = [1, 2, 3, 5]
    for sid, n in enumerate(emitted):
        pool.sess[sid]["pos"] += n                                     # lane_store finish: pos = p0 + emitted, no tap row kept
        assert pool.tap_tail(sid, 14 + n) is None
    for step in range(3):
        at = [14 + n + step for n in emitted]
        pool._fed(list(range(4)), [1] * 4, {}, [rows(p, p + 1) for p in at])
    for sid, n in enumerate(emitted):
        assert pool.tap_tail(sid, 17 + n)[:, 0].tolist() == list(range(14 + n, 17 + n))


def _lane_store(pool, monkeypatch, retry):
    from kyojin_core.backends.lane_store_torch import TorchLaneStore
    from kyojin_core.server import batch_vram
    monkeypatch.setattr(batch_vram, "retry_on_oom", retry)
    store = TorchLaneStore.__new__(TorchLaneStore)
    store.host = SimpleNamespace(pool=pool, _free_for_retry=None, _copy_ahead=lambda rows: True)
    return store


class Rewound(Exception):
    pass


def test_oom_restore_of_a_mixed_step_truncates_the_ring(monkeypatch):
    pool = _filled()

    def retry(run, passes, free, restore, **_):
        pool._fed([0, 1], [2, 2], {}, [rows(14, 16)] * 2)              # went through before the failure
        restore()
        raise Rewound

    lanes = [SimpleNamespace(sid=i) for i in (0, 1)]
    with pytest.raises(Rewound):
        _lane_store(pool, monkeypatch, retry).mixed(lanes, [[1, 2], [1, 2]], [], 0)
    for sid in (0, 1):
        assert pool.tap_tail(sid, 16) is None and pool.tap_tail(sid, 14)[:, 0].tolist() == [10, 11, 12, 13]


def test_oom_rewind_of_a_decode_step_truncates_the_ring(monkeypatch):
    from kyojin_core.engine import graph_decode_ops
    pool = _filled()
    monkeypatch.setattr(graph_decode_ops, "fix_state_n", lambda state, n: None)

    def retry(run, passes, free, rewind, **_):
        pool._fed([0], [1], {}, [rows(14, 15)])
        rewind()
        raise Rewound

    dec = [SimpleNamespace(sid=i, pick=None, nxt=1) for i in (0, 1)]
    with pytest.raises(Rewound):
        _lane_store(pool, monkeypatch, retry)._launch(dec)
    assert pool.tap_tail(0, 15) is None and pool.tap_tail(0, 14)[:, 0].tolist() == [10, 11, 12, 13]


def _head(cls, **kw):
    dr = cls.__new__(cls)
    dr.__dict__.update(kw)
    return dr


def _real_heads():
    from kyojin_core.spec.drafters import CopyDrafter
    from kyojin_core.spec.heads.context_drafter import ContextDrafter
    from kyojin_core.spec.heads.mhc_dspark import MhcDsparkHead
    from kyojin_core.spec.heads.paired_mtp import MtpDrafter
    from kyojin_core.spec.heads.shared_kv import SharedKvDrafter
    return {"shared_kv": SimpleNamespace(taps=["h"], dr=_head(SharedKvDrafter), vram_off=False),
            "context_mhc_dspark": SimpleNamespace(taps=["h"], dr=_head(ContextDrafter, head=_head(MhcDsparkHead)), vram_off=False),
            "copy_only": SimpleNamespace(taps=[], dr=_head(CopyDrafter), vram_off=False),
            "no_tap": SimpleNamespace(taps=[], dr=_head(MtpDrafter), vram_off=False),
            "vram_off": SimpleNamespace(taps=["h"], dr=_head(MtpDrafter), vram_off=True)}


@pytest.mark.parametrize("name", ["shared_kv", "context_mhc_dspark", "copy_only", "no_tap", "vram_off"])
def test_real_heads_that_need_no_rows_allocate_and_copy_nothing(monkeypatch, name):
    gs = _real_heads()[name]
    assert not needs_taps(gs)
    made = []
    monkeypatch.setattr(TapRing, "__init__", lambda *a, **kw: made.append("ring"))
    monkeypatch.setattr(TapRing, "put", lambda *a: made.append("copy"))
    pool = _pool(tap_ring.ROWS if needs_taps(gs) else 0)
    pool.sess[0]["gspec"] = gs
    pool._fed([0], [1], {}, [rows(10, 11)])
    assert made == [] and "ring" not in pool.sess[0]


def test_a_head_that_restarts_cold_needs_rows_until_it_is_refused():
    from kyojin_core.spec.heads.paired_mtp import MtpDrafter
    gs = SimpleNamespace(taps=["h"], dr=_head(MtpDrafter), vram_off=False)
    assert needs_taps(gs)
    gs.dr.vram_off = True
    assert not needs_taps(gs)


def test_a_head_refused_after_the_ring_exists_gets_no_more_copies():
    pool = _filled(1)
    pool.sess[0]["gspec"] = SimpleNamespace(vram_off=True)             # refused (or OOM) after the pool armed its rings
    pool._fed([0], [1], {}, [rows(14, 15)])
    assert pool.tap_tail(0, 15) is None


@pytest.mark.parametrize("refused_in_prep", [False, True])
def test_resume_never_feeds_a_head_whose_kv_was_refused(monkeypatch, world, refused_in_prep):
    ex, mk = world
    gs = mk(Toy())
    prompt = [(5 * i + 1) % 61 for i in range(30)]
    hist = prompt + plain(prompt, 1)
    p, fed, prep = len(hist) - 1, [], gs._prep_decode
    feed = gs.dr.feed
    monkeypatch.setattr(gs.dr, "feed", lambda taps: (fed.append(int(taps.shape[0])), feed(taps))[1])

    def refuse(*a):
        prep(*a)
        gs.vram_off = refused_in_prep

    monkeypatch.setattr(gs, "_prep_decode", refuse)
    tail = torch.tensor([[float((hist[j] * 3 + j) % 13)] for j in range(p - 12, p)])
    assert gs.resume(hist, 8, fed=False, tail=lambda: tail) == plain(prompt, 8)
    assert (12 not in fed) if refused_in_prep else fed[0] == 12
