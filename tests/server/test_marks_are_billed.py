# SPDX-License-Identifier: MIT
"""The prefix marks of a session are device memory of its own: a copy of the window rows of every sliding layer per mark (8 users of 8K on a 24 GiB
card: 1.2 GiB the admission did not count, more than its margin). The bytes billed for a request are the bytes its marks hold once its prompt is read."""
import time
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.engine import host_park  # noqa: E402
from kyojin_core.engine.runtime_iface import get_runtime  # noqa: E402
from kyojin_core.kv import window_rows as WR  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.batch_vram import session_marks  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from tests.server.test_batch_engine import BPool, _exact_kv_rows  # noqa: E402
from tests.server.test_prefix_lead_marks import CAP, OPEN, SYS, W, RingEx, RingPool, ask, ref, user  # noqa: E402

ROW = 2 * 4                                                           # kk + vv, one fp32 each
CONV = 16 * 4                                                         # the short-conv ring a mark copies too


class FullPool(BPool):
    """a window ring beside a full-attention layer: nothing but the ring is copied by a mark"""

    def open(self):
        sid = super().open()
        self.sess[sid]["ex"] = RingEx(conv=False)
        return sid


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    made = []

    def build(pool=RingPool):
        eng = BatchGraphEngine(pool(4), ctx=512, slots=4, log=lambda *a: None)
        eng.start()
        made.append(eng)
        return eng
    yield build
    for e in made:
        e.stop()


def _marks(eng):
    """[(session, its bytes, one mark's bytes beside window rows, its rings)] of the sessions holding a mark"""
    return [(s, *session_marks(s)) for s in eng.pool.sess.values() if s.get("psnap")]


@pytest.mark.parametrize("pool, other", [(RingPool, CONV), (FullPool, 0)])
def test_the_bytes_billed_are_the_bytes_the_marks_hold(engine, pool, other):
    eng = engine(pool)
    ids = SYS + user(1, 0) + OPEN
    ask(eng, ids)
    (sess, held, each, rings), = _marks(eng)
    points = [len(SYS), len(ids) - len(OPEN)]
    assert rings == {(W, False): ROW} and each == other
    assert held == 2 * (W * ROW + other)                              # two marks, two copies of the window
    assert SI.marks_due(points, len(ids) + 6, rings, each) == held


def test_the_bill_follows_the_byte_cap_of_the_marks(engine, monkeypatch):
    """a long conversation cut at every turn: past the cap the oldest inner marks go, in the bill as on the card"""
    monkeypatch.setattr(SI, "lead_snaps_mb", lambda free=None: 3.5 * (W * ROW + CONV) / 1e6)
    eng = engine()
    ids = SYS + [t for k in range(5) for t in user(k, k)] + OPEN
    cuts = tuple(range(len(SYS), len(ids), 30))
    h = eng.submit(ids, max_new=4, cuts=cuts, stop_ids=())
    while h.events.get(timeout=20)[0] != "done":
        pass
    (sess, held, each, rings), = _marks(eng)
    assert SI.marks_due(cuts, len(ids) + 4, rings, each) == held == 3 * (W * ROW + CONV)


def test_a_layer_still_on_live_rows_owes_no_mark():
    st = {"_win_rows": True, "_ring_win": 2048, "n": 0, "kk": torch.zeros(2, 256, 64), "vv": torch.zeros(2, 256, 64)}
    rings = WR.ring_bytes({"w": st, "full": {"kk": torch.zeros(2, 9, 64), "vv": torch.zeros(2, 9, 64), "n": 0}, "none": None})
    assert rings == {(2048, True): 1024.0}
    assert SI.marks_due([1000], 1100, rings, 0) == 0                  # row = position: the mark is a counter
    assert SI.marks_due([1000], 9000, rings, 0) == 1000 * 1024        # the same prompt with a long reply: a ring from its first token
    assert SI.marks_due([4096, 8000], 9000, rings, 0) == 2 * 2048 * 1024


def test_a_recurrent_state_is_billed_before_its_first_mark():
    sess = {"ex": NS(state={"r": {"rec": torch.zeros(1, 100)}}), "pos": 0}
    kind = SI._kind_of(sess["ex"].state["r"])
    assert kind.name in SI._INPLACE_KINDS and session_marks(sess) == (0, 400, {})
    assert SI.marks_due([10, 20], 30, {}, 400) == 800


def test_a_gated_recurrent_state_is_billed_too():
    """its marks copy hist and S like any recurrent slot's: left out of the count, admission gave that memory away twice"""
    sess = {"ex": NS(state={"r": {"hist": torch.zeros(1, 60), "S": torch.zeros(1, 40), "_gdp": True}}), "pos": 0}
    assert SI._kind_of(sess["ex"].state["r"]).name == "gdp_recurrent" and session_marks(sess) == (0, 400, {})


def _admission(monkeypatch, eng, free):
    _exact_kv_rows(monkeypatch)
    for name, fn in (("is_available", lambda: True), ("mem_get_info", lambda *a: (free["b"], 24 << 30)), ("memory_reserved", lambda *a: 0),
                     ("memory_allocated", lambda *a: 0), ("empty_cache", lambda: None),
                     ("get_device_properties", lambda *a: NS(is_integrated=free["shared"])), ("current_device", lambda: 0)):
        monkeypatch.setattr(torch.cuda, name, fn)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))


def _ring_layer(rows=3072):
    return {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64), "n": 8000, "_ring": rows, "_ring_win": 2048, "_win_rows": 9000}


def test_a_wave_waits_for_the_marks_its_running_lanes_still_owe(monkeypatch):
    """admitted together, the lanes of a wave have no mark yet: free memory does not show them, the admission must"""
    eng = BatchGraphEngine(BPool(4), ctx=100000, slots=4, log=lambda *a: None)
    req = lambda: NS(ids=[0] * 8000, max_new=1000, cuts=(4096, 7990))
    eng.pool.sess = {1: {"ex": NS(state={"w": _ring_layer()}), "pos": 512}}
    eng.act = {1: NS(sid=1, dr=None, s=req())}
    free = {"b": 0, "shared": True}
    _admission(monkeypatch, eng, free)
    mark = 2048 * 1024                                                # 2 MiB: 1 KiB a row
    kv = 3072 * 1024                                                  # the queued request's own ring
    free["b"] = (4 << 30) + kv + 4 * mark - 100                       # 4 GiB unified admission margin + ring + two marks each, none taken yet
    assert not eng._vram_admits(req()) and eng.stats["admit_marks_mib"] == 8.0
    free["b"] += 200
    assert eng._vram_admits(req())
    sess = eng.pool.sess[1]
    sess["lead_snaps"] = [([0] * 4096, SI.snapshot_prefix(sess["ex"].state, ring_at=4096))]
    free["b"] -= mark                                                 # its first mark is on the card: free memory shows it, it is not billed twice
    assert eng._vram_admits(req()) and eng.stats["admit_marks_mib"] == 6.0
    sess["pos"] = 8000                                                # prompt read: what it holds is what it will hold
    assert eng._vram_admits(req()) and eng.stats["admit_marks_mib"] == 4.0 and "admit_vram_error" not in eng.stats


def test_a_multi_turn_chat_still_finds_every_mark(engine):
    eng = engine()
    ids = SYS + user(1, 0) + OPEN
    cached = []
    for t in range(1, 5):
        toks, c = ask(eng, ids)
        assert toks == ref(ids, 6)
        cached.append((c, len(ids)))
        ids = ids[:-len(OPEN)] + toks[:3] + user(1, t) + OPEN        # the template renders the reply shorter than it was written
        time.sleep(0.05)
    assert [c for c, _ in cached] == [0] + [n - len(OPEN) for _, n in cached[:-1]]
    edited = SYS + user(9, 9) + OPEN
    toks, c = ask(eng, edited)
    assert c == len(SYS) and toks == ref(edited, 6) and CAP < len(ids)


@pytest.fixture
def own_memory(monkeypatch):
    """the toy arrays stand for a card with memory of its own: what a mark copies for host RAM is tagged as _to_host tags it"""
    def away(v, pend, own=False):
        h = v.clone()
        h._home = torch.device("cuda")
        return h
    monkeypatch.setattr(SI, "marks_leave", lambda x: True)
    monkeypatch.setattr(SI, "_to_host", away)
    # on an APU the host copies are the card's memory and are counted: the machine running the test must not answer
    monkeypatch.setattr(type(get_runtime("torch")), "shares_host_memory", lambda self, dev=None: False)


def test_the_window_rows_of_a_mark_leave_a_card_with_memory_of_its_own(engine, own_memory):
    eng = engine(FullPool)
    ids = SYS + user(1, 0) + OPEN
    ask(eng, ids)
    (sess, held, each, rings), = _marks(eng)
    assert [len(e[0]) for e in sess["lead_snaps"]] == [len(SYS), len(ids) - len(OPEN)]
    assert (held, each, rings) == (0, 0, {})                          # both marks are there, none of their bytes on the card
    assert SI.marks_due([len(SYS), len(ids) - 2], len(ids) + 6, rings, each) == 0


def test_a_multi_turn_chat_finds_the_marks_left_in_host_ram(engine, own_memory):
    test_a_multi_turn_chat_still_finds_every_mark(engine)


def test_where_a_mark_goes_follows_the_memory_of_the_card(monkeypatch):
    shared = {"v": False}
    monkeypatch.setattr(SI, "get_runtime", lambda name: NS(shares_host_memory=lambda dev=None: shared["v"]))
    card = torch.device("cuda")
    assert SI.marks_leave(card) and not SI.marks_leave(torch.zeros(1)) and not SI.marks_leave(torch.device("cpu"))
    shared["v"] = True
    assert not SI.marks_leave(card)


@pytest.mark.parametrize("leave", [True, False])
def test_the_earlier_marks_of_a_parked_conversation_come_back_where_marks_live(monkeypatch, leave):
    monkeypatch.setattr(SI, "marks_leave", lambda x: leave)
    moved = []
    monkeypatch.setattr(host_park, "_to_device", lambda x, dev: moved.append(dev) or x)
    rows = torch.zeros(1, W, 1)
    tree = {"swa": ["ring", 40, 32, CAP, rows, rows.clone(), W], "full": ["n", {}]}
    snap = host_park._mark_of(tree, RingEx(conv=False).state, 40, "card")
    assert snap["swa"][:4] == ("ring", 40, 32, CAP) and snap["swa"][4] is rows and snap["full"] == ("n", 40)
    assert moved == ([] if leave else ["card"]) and hasattr(rows, "_home") == leave
