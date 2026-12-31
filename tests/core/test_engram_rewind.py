"""EngramStatic.rewind: a T-row pass then rewind(keep) leaves the same n-gram history as a pass of the first `keep` rows."""
from typing import Dict

import numpy as np

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
from kyojin_core.engine.ngram_hash import engram_compute_ids
from kyojin_core.spec.state_iface import EngramStatic, snapshot_states, rewind_states

NG, HEADS = 3, 2
KW = dict(ngram=NG, heads=HEADS, mult=[3, 5, 7], primes=[11, 13, 17, 19], offs=[0, 11, 24, 41], pad_id=0)
TM = list(range(64))


def _state():
    return {"toks": np.empty(0, dtype=np.int64), "_tm_np": None, "_dev_w": None}


def _slots(st) -> Dict[str, object]:
    return {"e": st}


def _pass(st, toks):
    return engram_compute_ids(np.asarray(toks, dtype=np.int64), st, token_map=TM, **KW)


def test_engram_rewind_matches_short_pass():
    for keep in (1, 2, 4):
        ea, eb = _state(), _state()
        _pass(ea, [5, 9, 12, 7]); _pass(eb, [5, 9, 12, 7])
        snap = snapshot_states(_slots(ea))
        _pass(ea, [20, 21, 22, 23])
        assert rewind_states(_slots(ea), snap, keep)
        _pass(eb, [20, 21, 22, 23][:keep])
        assert np.array_equal(ea["toks"], eb["toks"])
        ia, _ = _pass(ea, [30]); ib, _ = _pass(eb, [30])
        assert np.array_equal(ia, ib)


def test_engram_rewind_short_history_and_keep0():
    ea = _state()
    snap = snapshot_states(_slots(ea))
    _pass(ea, [4, 6, 8])
    assert rewind_states(_slots(ea), snap, 1)
    assert ea["toks"].tolist() == [4]
    snap = snapshot_states(_slots(ea))
    _pass(ea, [1, 2])
    assert rewind_states(_slots(ea), snap, 0)
    assert ea["toks"].tolist() == [4]


def test_engram_rewind_refuses_foreign_record():
    st = _state()
    _pass(st, [5, 9])
    snap = {"toks": np.asarray([1, 2], dtype=np.int64)}
    assert EngramStatic().rewind(st, snap, 1) is False


def test_engram_clone_prefix_at_exact_end():
    """a kept session cloned at its exact end (no prefix snapshot): host n-gram history is copied, not shared, and the rows are rebuilt"""
    from kyojin_core.spec.state_iface import clone_prefix
    src = _state()
    _pass(src, [5, 6, 7, 8, 9])
    dst = {"toks": np.empty(0, dtype=np.int64), "_tm_np": None, "_dev_w": None, "_rows_ready": True}
    n = int(src["toks"].size)
    assert clone_prefix(_slots(src), _slots(dst), n, src_pos=n) is True
    assert np.array_equal(dst["toks"], src["toks"]) and dst["toks"] is not src["toks"]
    assert dst["_rows_ready"] is False


def test_engram_marks_inside_a_pass_equal_the_split_ones(monkeypatch):
    """a prompt read past its marks: the history kept at each one is the one a pass that stops there leaves, also with fewer rows than the n-gram looks back"""
    from kyojin_core.graph import engram_block as EB
    from kyojin_core.spec import state_iface as SI
    toks = [5, 9, 12, 7, 20, 21, 22, 23]
    st = _state()
    _pass(st, toks[:1])
    assert SI.prefix_taps_at(_slots(st)) is False                      # no accelerator: the split stays
    EB.tap_history(st, 1, NG, "cpu")
    assert SI.prefix_taps_at(_slots(st)) is False
    monkeypatch.setattr(EB, "block_taps", lambda dev: True)
    EB.tap_history(st, 1, NG, "cuda:0")
    assert SI.prefix_taps_at(_slots(st)) is True
    SI.tap_rows(_slots(st), 1, 8, (2, 5, 8))
    _pass(st, toks[1:])
    EB.tap_history(st, 7, NG, "cuda:0")
    for at in (2, 5, 8):
        cut = _state()
        _pass(cut, toks[:at])
        assert SI.taps_ready(_slots(st), at) and SI.tapped_where_past(_slots(st), at, 8)
        got, want = SI.snapshot_prefix(_slots(st), at=at), SI.snapshot_prefix(_slots(cut))
        assert np.array_equal(got["e"][-1], want["e"][-1]), at
    assert st["toks"].tolist() == toks[-2:]
