import pytest
pytest.importorskip("torch")

import torch

from kyojin_core.engine.kv_disk import _has_key
from kyojin_core.spec.state_iface import clone_prefix


def _ring_state(n, cap=2048, win=1024):
    return {"kk": torch.arange(cap, dtype=torch.float16).repeat(1, 1).reshape(1, cap, 1).repeat(1, 1, 2),
            "vv": torch.zeros(1, cap, 2, dtype=torch.float16), "n": n, "_ring": cap, "_ring_win": win}


def test_ring_clone_within_slack():
    src, dst = {"kv0": _ring_state(5000)}, {"kv0": {}}
    assert clone_prefix(src, dst, 4500)                       # 500 rows back <= cap - win = 1024: the window of n is still in the ring
    assert dst["kv0"]["n"] == 4500 and dst["kv0"]["_ring"] == 2048
    assert dst["kv0"]["kk"] is not src["kv0"]["kk"]


def test_ring_clone_refused_past_slack():
    src, dst = {"kv0": _ring_state(5000)}, {"kv0": {}}
    assert not clone_prefix(src, dst, 3000)                   # the rows of [n - win, n) were overwritten
    assert not clone_prefix(src, {"kv0": {}}, 6000)           # n beyond the source


def test_has_key_walks_nested_trees():
    assert _has_key({"a": [{"b": {"_ring": 1}}]}, "_ring")
    assert not _has_key({"a": [{"b": {"kk": 1}}]}, "_ring")


# ---- the ring remembers how far it was written: two rewinds in a row (Muse Glimmer: window 2048, ring 3072) ----
def _muse_session():
    from types import SimpleNamespace
    from kyojin_core.engine import kv_ring
    st = {}
    kv_ring.alloc_static_kv(st, torch, 1, 1, 0, 2048, True, "cpu", dtype=torch.float32)
    assert st["_ring"] == 3072
    return {"ex": SimpleNamespace(state={"swa": st}), "pos": 0, "logits": None}


def _read(s, upto, salt):
    """rows [pos, upto) of the session: the key of row p is p + salt"""
    from kyojin_core.engine import kv_ring
    for a in range(s["pos"], upto, 512):
        k = (torch.arange(a, min(upto, a + 512)).float() + salt).reshape(-1, 1, 1)
        kv_ring.write_window_kv(s["ex"].state["swa"], torch, k, k, a, 2048, True)
    s["pos"] = upto


def _reuse(s, ids, fed):
    from types import SimpleNamespace
    from kyojin_core.graph.sessions import SessionPool
    pool = SimpleNamespace(sess={0: s}, _restore_mark=SessionPool._restore_mark, _spec_mark_fallback=lambda sid, ids, n: n)
    return SessionPool.reuse_prefix(pool, 0, ids, fed)


def _lost(s, n):
    """window keys of position n that the ring no longer holds (conversation of salt 0 below n)"""
    pos = torch.arange(n - 2047, n)
    return int((s["ex"].state["swa"]["kk"][0, pos % 3072, 0] != pos.float()).sum())


def _two_turns():
    """8000 rows read, then the next request goes back to 7100 (within the slack) and reads 10 rows of its own"""
    s, first = _muse_session(), list(range(8000))
    _read(s, 8000, 0)
    second = first[:7100] + [-1 - i for i in range(10)]
    assert _reuse(s, second + [-99], first) == 7100
    _read(s, 7110, 100000)
    return s, second


def test_a_second_rewind_counts_the_rows_of_the_abandoned_turn():
    from kyojin_core.spec import state_iface as SI
    s, fed = _two_turns()
    states = s["ex"].state
    assert _lost(s, 6200) == 775                              # the ring really lost them, although 7110 - 6200 is under the slack of 1024
    assert not SI.rings_hold(states, 7110, 6200) and not SI.rewinds_in_place(states, 7110, 6200)
    assert not SI.clone_prefix(states, {"swa": {}}, 6200, src_pos=7110)
    assert not SI.restore_prefix(states, {"swa": ("n", 6200)}, pos=7110) and states["swa"]["n"] == 7110
    assert not SI.rewind_states(states, {"swa": {"n": 0}}, 6200)
    assert _reuse(s, fed[:6200] + [-5, -6], fed) == 0 and states["swa"]["n"] == 0 and "_ring_hi" not in states["swa"]


def test_the_watermark_still_allows_what_the_ring_holds_and_goes_with_a_reset():
    from kyojin_core.spec import state_iface as SI
    s, _ = _two_turns()
    states = s["ex"].state
    assert SI.rings_hold(states, 7110, 7050) and _lost(s, 7050) == 0
    dst = {"swa": {}}
    assert SI.clone_prefix(states, dst, 7050, src_pos=7110)
    assert not SI.rings_hold(dst, 7050, 6900)                 # the clone holds the abandoned rows too (written up to 8000)
    SI.reset_states(states)
    s["pos"] = 0
    _read(s, 5000, 0)
    assert SI.rings_hold(states, 5000, 4100)                  # nothing of the earlier sequence is counted


def test_a_pass_that_died_counts_its_rows():
    from kyojin_core.spec import state_iface as SI
    s = _muse_session()
    _read(s, 5000, 0)
    states = s["ex"].state
    assert SI.pass_rewinds(states, 5000, 900)                 # the pass may die and run again; it wrote up to 5900 either way
    assert not SI.rings_hold(states, 5000, 4700) and SI.rings_hold(states, 5000, 4900)


def test_a_copied_window_resets_the_watermark_to_what_it_restored():
    from kyojin_core.spec import state_iface as SI
    s = _muse_session()
    _read(s, 3000, 0)
    states = s["ex"].state
    mark = SI.snapshot_prefix(states, ring_at=3000)
    _read(s, 9000, 0)
    assert SI.restore_prefix(states, mark, pos=9000)          # the rows [952, 3000) are back
    assert SI.rings_hold(states, 3000, 3000) and _lost(s, 3000) == 0
    assert not SI.rings_hold(states, 3000, 2900)              # older ones are another turn's
