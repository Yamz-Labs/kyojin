# SPDX-License-Identifier: MIT
"""engine/state_cut, prompt_read.tap_tail_cut, marks.disk_row, engine/host_park: going back to a row the engine still holds"""
import types

import numpy as np
import pytest

from kyojin_core.engine import state_cut as C
from kyojin_core.engine.marks import disk_row
from kyojin_core.engine.prefix_cache import PrefixPolicy
from kyojin_core.engine.prompt_read import tap_tail_cut


def test_kept_points_stay_bounded_and_spread():
    cuts = ()
    for n in range(100, 2100, 100):
        cuts = C.note(cuts, n, {"s": n})
    rows = [c[0] for c in cuts]
    assert len(rows) == C.CUTS_MAX and rows[0] == 100 and rows[-1] == 2000 and rows == sorted(rows)
    assert C.deepest(cuts, 2000)[0] == 2000 and C.deepest(cuts, 99) is None
    back = C.note(cuts, 150, {"s": 0})                                 # the state went back: the points after it are gone
    assert [c[0] for c in back] == [100, 150]
    assert C.spread(cuts, lambda c: 10, 35)[-1][0] == 2000 and len(C.spread(cuts, lambda c: 10, 35)) == 3 and C.spread(cuts, lambda c: 10, 5) == ()


def test_the_point_before_the_newest_stays_over_the_byte_cap():
    """200 MB a point, 512 MB: keeping only [61431, 262300] made a prompt that shares 262136 rows restart at 61431"""
    size, cuts = (lambda c: 200_000_000), ()
    for n in (61431, 262136, 262300):
        cuts = C.note(cuts, n, {"s": n}, size, 512e6)
    assert [c[0] for c in cuts] == [61431, 262136, 262300] and C.deepest(cuts, 262136)[0] == 262136
    for n in (327600, 327700):                                          # the conversation grows: still three, the newest pair moves on
        cuts = C.note(cuts, n, {"s": n}, size, 512e6)
    assert [c[0] for c in cuts] == [61431, 327600, 327700]


def test_a_point_kept_half_read_serves_a_prompt_that_goes_on_past_the_tail():
    cuts = C.note(C.note((), 100, {"s": 1}), 200, {"s": 2}, half=16)
    assert C.half(cuts[0]) == 0 and C.half(cuts[1]) == 16
    assert C.deepest(cuts, 216)[0] == 200 and C.deepest(cuts, 215)[0] == 100


def test_tap_tail_cut():
    tail = (10, [np.arange(4), np.arange(6)], 10)                      # the taps of rows 10..19
    base, kept, n = tap_tail_cut(tail, 16)
    assert (base, n, [len(k) for k in kept]) == (10, 6, [4, 2])
    assert tap_tail_cut(tail, 10) is None and tap_tail_cut(None, 5) is None and tap_tail_cut(tail, 20)[2] == 10


def test_disk_row_is_the_last_turn_cut():
    assert disk_row(100, (40, 90)) == 90 and disk_row(100) == 99 and disk_row(0) == 0


def test_a_cut_that_only_takes_the_reply_off():
    assert PrefixPolicy.reply_only(1000, 1000) and PrefixPolicy.reply_only(980, 1000)
    assert not PrefixPolicy.reply_only(500, 1000) and not PrefixPolicy.reply_only(500, 0)


def _sess(torch, n, rows=64):
    kk = torch.arange(2 * rows * 3, dtype=torch.float32).reshape(2, rows, 3)
    st = {"kv": {"kk": kk, "vv": kk + 1, "n": n}}
    return {"ex": types.SimpleNamespace(state=st, rope_delta=0), "pos": n, "psnap": (list(range(n - 8)), {"kv": ("n", n - 8)})}


def test_host_park_keeps_the_reply_and_serves_any_shorter_prefix():
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import kv_disk
    from kyojin_core.engine.host_park import HostPark
    p, a = HostPark(log=lambda *_: None, free=lambda: 1 << 30), _sess(torch, 40)
    want = a["ex"].state["kv"]["kk"][:, :30].clone()
    assert p.save(a, list(range(40)), [99], keep=2, least=4)
    a["ex"].state["kv"]["kk"].zero_()                                  # the next conversation writes over the live rows
    ask = list(range(30)) + [77] * 9
    assert p.peek(ask) == 30 and p.peek(ask, above=30) == 0 and p.peek(list(range(20))) == 19 and p.peek([5]) == 0
    tree, _ = p.load(ask, 30)
    assert len(p) == 1 and kv_disk.torch_restore(a, tree, ask, 30)               # it stays for the next client of the prefix
    assert a["pos"] == 30 and torch.equal(a["ex"].state["kv"]["kk"][:, :30], want)


def test_host_park_is_bounded_and_keeps_the_conversation_that_comes_back():
    torch = pytest.importorskip("torch")
    from kyojin_core.engine.host_park import HostPark
    size = 2 * 40 * 3 * 4 * 2
    p = HostPark(log=lambda *_: None, free=lambda: 4 * size)           # room for one entry
    assert p.save(_sess(torch, 40), list(range(40)), [99], keep=2, least=4) and p.bytes() == size
    assert not p.save(_sess(torch, 40), list(range(40)), [99], keep=2, least=41)
    other = [7] + list(range(39))
    p.free = lambda: 0
    back = list(range(40)) + [1]
    assert p.save(_sess(torch, 40), other, back, keep=1, least=4) and p.peek(back) == 40       # it stays until the prompt that goes on from it is read
    p.clear()
    assert p.save(_sess(torch, 40), [8] + other[1:], [99], keep=1, least=4) is False           # no room at all: nothing is copied


def test_host_park_total_stays_a_share_of_the_ram_it_found():
    torch = pytest.importorskip("torch")
    from kyojin_core.engine.host_park import HostPark
    size = 2 * 40 * 3 * 4 * 2
    p = HostPark(log=lambda *_: None)
    p.free = lambda: int(7 * size) - p.bytes()                             # the parked copies come out of the available RAM
    for k in range(10):
        assert p.save(_sess(torch, 40), [k] + list(range(39)), [99], keep=1024, least=4)
    assert len(p) == 4 and p.bytes() == 4 * size and p.peek([9] + list(range(39)) + [1]) == 40


def test_host_park_says_why_a_conversation_is_not_kept():
    torch = pytest.importorskip("torch")
    from kyojin_core.engine.host_park import HostPark
    said = []
    p = HostPark(log=said.append, free=lambda: 0)
    assert not p.save(_sess(torch, 40), list(range(40)), [99], keep=2, least=4)
    assert said == [said[0]] and "40 tokens NOT kept" in said[0] and "host budget" in said[0]
    unmarked = _sess(torch, 40)
    del unmarked["psnap"]
    assert not p.save(unmarked, list(range(40)), [99], keep=2, least=4)
    assert len(said) == 2 and "no prompt-end mark" in said[1]
    assert not p.save(unmarked, list(range(3)), [99], keep=2, least=4) and len(said) == 2      # too short to be worth a copy: silent


@pytest.mark.parametrize("available,total,want_u,want_d", [(24, 128, 8, 18), (5, 128, -11, -1), (6, 16, 4, 4)])
def test_host_park_leaves_a_floor_of_host_ram(monkeypatch, available, total, want_u, want_d):
    from kyojin_core.engine import host_park
    from kyojin_core.graph import sessions
    monkeypatch.setattr(sessions, "_host_mem", lambda: (available << 30, total << 30))
    assert host_park._ram_free(unified=True) == want_u << 30
    assert host_park._ram_free(unified=False) == want_d << 30


@pytest.mark.parametrize("same", [44, 24])                                # the conversation goes on / its history was edited from row 24
def test_a_restored_session_parks_again_by_appending_to_its_own_copy(same):
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import kv_disk
    from kyojin_core.engine.host_park import HostPark
    p, a, ids = HostPark(log=lambda *_: None, free=lambda: 1 << 30), _sess(torch, 40), list(range(40))
    assert p.save(a, ids, [99], keep=2, least=4)
    buf = p.held[0][4]["kv", "kk"]
    tree, _ = p.load(ids[:30] + [99], 30)
    b = _sess(torch, 8)
    assert kv_disk.torch_restore(b, tree, ids[:30], 30)
    p.restored(b, ids[:30], 30, None)
    live = b["ex"].state["kv"]
    now = ids[:min(same, 30)] + [500 + i for i in range(44 - min(same, 30))]     # rows past the restored 30 are new, and so are the edited ones
    grown = {k: torch.full((2, 44, 3), -1.0) for k in ("kk", "vv")}
    for k, v in grown.items():
        v[:, :30] = live[k][:, :30]
        v[:, min(same, 30):] = torch.arange(2 * (44 - min(same, 30)) * 3, dtype=torch.float32).reshape(2, -1, 3) + 1000
    live.update(grown, n=44)
    b.update(pos=44, psnap=(now[:36], {"kv": ("n", 36)}))
    assert p.save(b, now, [99], keep=2, least=4) and "park_rows" not in b
    again = p.held[-1][4]["kv", "kk"]                                  # it left the parked conversation under its end: that one stays whole
    assert len(p) == 2 and again.data_ptr() != buf.data_ptr() and torch.equal(again[:44], grown["kk"].transpose(0, 1))
    assert torch.equal(p.held[-1][4]["kv", "vv"][:44], grown["vv"].transpose(0, 1))
    assert torch.equal(buf[:40], torch.arange(2 * 64 * 3, dtype=torch.float32).reshape(2, 64, 3)[:, :40].transpose(0, 1))


def test_a_full_card_parks_a_head_at_a_time(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import host_park
    move = host_park._to_device

    def no_room(x, dev):
        if getattr(x, "ndim", 0) == 3:                                 # the row-first view: it needs a temporary on the card
            raise RuntimeError("CUDA out of memory")
        return move(x, dev)
    monkeypatch.setattr(host_park, "_to_device", no_room)
    a = _sess(torch, 40)
    p = host_park.HostPark(log=lambda *_: None, free=lambda: 1 << 30)
    assert p.save(a, list(range(40)), [99], keep=2, least=4)
    assert torch.equal(p.held[0][4]["kv", "kk"][:40], a["ex"].state["kv"]["kk"][:, :40].transpose(0, 1))


def test_an_evicted_kept_session_goes_to_host_ram_once(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import kv_disk
    from kyojin_core.engine.host_park import HostPark
    from kyojin_core.server.batch_slots import BatchSlotsMixin
    monkeypatch.setenv("KYOJIN_PC_KEEP", "4")
    monkeypatch.setenv("KYOJIN_PC_MIN", "4")
    eng, closed = BatchSlotsMixin(), []
    eng.pool = types.SimpleNamespace(sess={2: _sess(torch, 40), 3: _sess(torch, 20)}, close=closed.append)
    eng.sid, eng.stats, eng.log, eng.PARK_LEAST = 1, {}, lambda *_: None, 4
    eng.disk = None                                                 # no --kv-disk: host RAM is the only copy
    eng.prefix, eng.park = types.SimpleNamespace(donors={}), HostPark(log=eng.log, free=lambda: 1 << 30)
    want = eng.pool.sess[2]["ex"].state["kv"]["kk"][:, :30].clone()
    eng._evict([2, list(range(40))])
    eng._evict([3, list(range(20))])                                   # a shorter copy of the same rows: the longer entry serves them
    assert closed == [2, 3] and len(eng.park) == 1 and eng.stats["pc_park_evict"] == 1
    tree, _ = eng.park.load(list(range(30)) + [99], 30)
    back = _sess(torch, 8)
    assert kv_disk.torch_restore(back, tree, list(range(30)), 30) and torch.equal(back["ex"].state["kv"]["kk"][:, :30], want)
    eng.pool.sess[4] = _sess(torch, 40)
    eng._evict([4, list(range(40))], park=False)                       # a failed cut: nothing is kept
    assert len(eng.park) == 1                                          # still the first one only


def test_a_drafter_out_of_memory_costs_only_its_lane_the_draft():
    from kyojin_core.engine.tick import Tick
    lost, eng = [], Tick()
    eng._drafter_lost = lost.append

    def oom(*a):
        raise RuntimeError("CUDA out of memory. Tried to allocate 42.00 MiB")
    ln = types.SimpleNamespace(dr=types.SimpleNamespace(prefill_chunk=oom, feed=oom, state=types.SimpleNamespace()), hb=0)
    eng._dr_read(ln, "taps", 0, False)
    assert ln.dr is None and lost == [ln]
    ln.dr = types.SimpleNamespace(feed=lambda *_: 1 / 0, state=types.SimpleNamespace())
    with pytest.raises(ZeroDivisionError):                             # anything else is a bug: it goes up
        eng._dr_read(ln, "taps", 0, True)


def test_a_deeper_copy_takes_the_hit_session_when_every_other_one_is_busy():
    """the RAM hit is checked out of the kept list and every other session is busy: its session takes the deeper copy (opening one more
    failed the request; keeping the shallow hit read the whole history again on every turn)"""
    from kyojin_core.server.batch_slots import BatchSlotsMixin

    class Pool:
        max_sessions = 3

        def __init__(self):
            self.sess = {1: {}, 2: {}, 3: {}}

        def open(self):
            assert len(self.sess) < self.max_sessions
            self.sess[4] = {}
            return 4

        def close(self, sid):
            del self.sess[sid]
    eng = BatchSlotsMixin()
    eng.prefix = types.SimpleNamespace(resident=[], victim=lambda spare: None, donors={}, forget=lambda sid: None)
    eng.pool, eng.sid, eng.disk = Pool(), 1, None
    eng._disk_restore = lambda sid, ids, reached, rope_delta=None, tier=None: 38
    assert eng.prefix_deeper(None, [5] * 40, (2, 30), tier="park") == (4, 38)
    assert sorted(eng.pool.sess) == [1, 3, 4] and eng.kept == []
    eng.pool.sess = {1: {}, 2: {}, 3: {}}
    assert eng.prefix_deeper(None, [5] * 40, (1, 30), tier="park") == (1, 30)   # never the single session


@pytest.mark.parametrize("ids, parked", [(list(range(100)) + [7] * 300, True), (list(range(390)) + [7] * 10, False)])
def test_a_rewind_for_another_conversation_parks_the_history_first(ids, parked):
    from kyojin_core.server.batch_slots import BatchSlotsMixin
    kept = [2, list(range(400))]
    eng, cut = BatchSlotsMixin(), []
    eng.prefix, eng.sid = types.SimpleNamespace(resident=[kept], may_rewind=None), 1
    eng.pool = types.SimpleNamespace(sess={2: {"psnap": (list(range(380)), {})}}, reuse_prefix=lambda sid, a, b: cut.append("cut") or 100)
    eng._park_evicted = lambda ent: cut.append("park")
    eng._settle = lambda *a: None
    eng._rewind_kept(types.SimpleNamespace(ref=kept), ids, 0, False, lambda c: 100)
    assert cut == (["park", "cut"] if parked else ["cut"])


def _indexed_stepper():
    """a stepper over the slots of a sparse-attention hybrid, no MLX: key / value rows, the indexer's key rows, a recurrent slot. Arrays are views of one
    element, so they report the bytes of the real ones and take none"""
    from kyojin_core.engine.stepper_ops import Stepper

    def big(*shape):
        return np.broadcast_to(np.zeros((), np.float16), shape)
    kinds = {n: type(n, (dict,), {}) for n in ("FixedMlaKV", "IdxState", "FixedRecState")}   # the kinds match by class name
    st = Stepper.__new__(Stepper)
    st.ex = types.SimpleNamespace(state={"kv": kinds["FixedMlaKV"](k=big(1, 8, 655360, 256), v=big(1, 8, 655360, 256)),
                                         "idx": kinds["IdxState"](ikT=big(4096, 655360)), "rec": kinds["FixedRecState"](hist=big(3, 7680), S=big(32, 393216))})
    st.o, st.n = types.SimpleNamespace(flush_lane=lambda _: None, is_dev=lambda a: isinstance(a, np.ndarray)), 0
    return st


def _read(st, ids, points):
    for st.n in points:
        st.ex.state["rec"]["S"] = np.full((1,), st.n)                  # the recurrent slot is another value at every row
        st.snapshot()
    st.n, st.asked = len(ids), len(ids)
    st.ex.state["rec"]["S"] = np.full((1,), st.n)


def _start(st, ids):
    from kyojin_core.engine.scheduler import SnapshotPrefix
    from kyojin_core.engine.stepper_prefix import StateEntries

    class Eng(SnapshotPrefix):
        def _prefix_ns(self):
            return "x"
    eng = Eng()
    eng._init_prefix(StateEntries(lambda *_: {}))
    eng.st, eng.stats = st, {"pc_miss": 0, "pc_hit_cont": 0, "pc_hit_snap": 0}
    ln = types.SimpleNamespace(st=st, fed=list(ids), fed_ns="x", tt=None, pc_key=None)
    return next((take()[1] for _, take in eng.prefix_starts(ln, ids)), 0), eng


def test_a_long_indexed_prompt_sent_again_restarts_at_its_last_kept_point():
    """536K rows, the same prompt again: the index keys sit at their row, so the kept points hold the recurrent slot alone and fit their cap.
    They held the index buffers too, none was kept, and half of the prompt was read again (53 s)"""
    st, ids = _indexed_stepper(), list(range(535968))
    keys = st.ex.state["idx"]["ikT"]
    _read(st, ids, (516096, 524288, 532480))
    assert sum(map(st._cut_bytes, st._cuts)) < 512e6
    got, eng = _start(st, ids)
    assert got == st.n == 532480 and st.ex.state["rec"]["S"][0] == 532480 and st.ex.state["idx"]["ikT"] is keys
    assert not eng.prefix.entries                                      # no copy of a 536K state for 3488 rows


def test_the_save_before_a_cut_keeps_the_point_the_cut_goes_back_to():
    """eight points held: the save notes a ninth and drops the closest one, here the target; the cut then raised and the request failed"""
    st, ids = _indexed_stepper(), list(range(80000))
    _read(st, ids, range(8192, 80000, 8192))
    got, eng = _start(st, ids)
    assert got == st.n == 73728 and st.ex.state["rec"]["S"][0] == 73728 and len(eng.prefix.entries) == 1


def test_a_park_gives_host_ram_back_when_the_floor_is_gone():
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import host_park
    free, said = [1 << 30], []
    p = host_park.HostPark(log=said.append, free=lambda: free[0])
    for first in (0, 1000, 2000):
        assert p.save(_sess(torch, 40), list(range(first, first + 40)), [99], keep=8, least=4)
    size = p.bytes() // 3
    assert p.trim(now=100.0) == 0 and len(p) == 3                      # the floor stands: nothing to give back
    free[0] = -size                                                    # another process took one copy's worth under it
    assert p.trim(now=101.0) == 0                                      # looked a moment ago
    assert p.trim(now=103.0) == 1 and [e[0][0] for e in p.held] == [1000, 2000] and "dropped" in said[-1]
    free[0] = -10 * p.bytes()
    assert p.trim(now=106.0) == 2 and not len(p)
    assert not p.save(_sess(torch, 40), list(range(40)), [99], keep=8, least=4)      # and nothing new is kept while it lasts


def _paged_sess(torch, kind, cap, n):
    """one packed (KYOJIN_KV_BITS=4,4) or TurboQuant layer of capacity `cap`, n rows of it live"""
    if kind == "packed":
        from kyojin_core.kv import qc_static
        st, axis, keys = {}, 1, ("kk", "vv", "sk", "sv")
        qc_static.alloc(st, cap, 4, 256, 4, 4, "cpu")
    else:
        st, axis, keys = {"_tqfmt": (4, 4, 4, 256, 512)}, 2, ("tq_kw", "tq_vw", "tq_ks", "tq_vs")
        st.update({k: torch.zeros(1, 4, cap, 8, dtype=torch.int32) for k in keys})
        st["tq_hi"] = n
    for i, k in enumerate(keys):
        live = st[k].narrow(axis, 0, n)
        live.copy_((torch.arange(live.numel()).reshape(live.shape) % 251 + i).to(live.dtype))
    st["n"] = n
    sess = {"ex": types.SimpleNamespace(state={"kv": st}, rope_delta=0), "pos": n, "psnap": (list(range(n)), {"kv": ("n", n)})}
    return sess, axis, keys


@pytest.mark.parametrize("kind", ["packed", "tq"])
def test_a_paged_store_is_parked_at_its_live_pages_and_comes_back_bit_for_bit(kind):
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import kv_disk
    from kyojin_core.engine.host_park import HostPark
    cap, n, ids = 131072, 1000, list(range(1000))
    a, axis, keys = _paged_sess(torch, kind, cap, n)
    live = a["ex"].state["kv"]
    full = sum(live[k].nbytes for k in keys)
    p = HostPark(log=lambda *_: None, free=lambda: 1 << 30)
    assert p.save(a, ids, [99], keep=2, least=4)
    assert p.bytes() == full // cap * 1024                              # 4 pages of 256 rows, not the 131072 allocated
    tree, _ = p.load(ids + [99], n)
    held = tree["kv"][1]
    assert all(held[k].shape[axis] == 1024 and held[k].untyped_storage().nbytes() == held[k].nbytes for k in keys)

    def same(st, rows):
        return all(torch.equal(st[k].narrow(axis, 0, rows), live[k].narrow(axis, 0, rows)) for k in keys)
    fresh = {"ex": types.SimpleNamespace(state={"kv": {}}, rope_delta=0), "pos": 0}
    assert kv_disk.torch_restore(fresh, tree, ids, n) and fresh["ex"].state["kv"]["n"] == n and same(fresh["ex"].state["kv"], n)
    own, _, _ = _paged_sess(torch, kind, cap, 10)                       # a session with buffers of its own, and a shorter prefix (by row)
    assert kv_disk.torch_restore(own, tree, ids[:700], 700) and own["pos"] == 700 and same(own["ex"].state["kv"], 700)


def test_a_reset_session_lets_go_of_the_buffers_of_its_restored_park():
    torch = pytest.importorskip("torch")
    import gc
    import weakref
    from kyojin_core.engine import kv_disk
    from kyojin_core.engine.host_park import HostPark
    from kyojin_core.graph.sessions import _reset_sess
    from kyojin_core.server.batch_slots import BatchSlotsMixin
    p, ids = HostPark(log=lambda *_: None, free=lambda: 1 << 30), list(range(40))
    assert p.save(_sess(torch, 40), ids, [99], keep=2, least=4)
    buf = weakref.ref(p.held[0][4]["kv", "kk"])

    def restored():
        tree, _ = p.load(ids + [99], 40)
        b = _sess(torch, 8)
        assert kv_disk.torch_restore(b, tree, ids, 40)
        p.restored(b, ids, 40, None)
        assert "park_rows" in b
        return b
    one, two, three = restored(), restored(), restored()
    _reset_sess(one)
    BatchSlotsMixin._reset_in_place(types.SimpleNamespace(pool=types.SimpleNamespace(sess={0: two}), sid=0,
                                                          prefix=types.SimpleNamespace(forget=lambda sid: None)))
    assert kv_disk.torch_restore(three, {"kv": None}, [], 0) is not None            # another restore into it: the old buffers go too
    assert all("park_rows" not in s for s in (one, two, three))
    p.held.clear()
    p._took = p._out = None
    gc.collect()
    assert buf() is None
