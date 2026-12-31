# SPDX-License-Identifier: MIT
"""What an out-of-memory must not cost for good: an image encode gets kept memory back and runs again; drafting comes back once the card has room."""
import types

import pytest

from kyojin_core.vision.base import drive


def _vision(fails, steps):
    from kyojin_core.vision.base import Vision
    calls = []

    def encode(prep):
        calls.append(prep)
        if len(calls) <= fails:
            raise RuntimeError("CUDA out of memory. Tried to allocate 192.00 MiB")
        return "rows"
    v = Vision(types.SimpleNamespace(encode=encode, image_token_id=1))
    if steps is not None:
        v.reclaim = lambda: iter([None] * steps)
    return v, calls


def test_an_image_encode_out_of_memory_runs_again_after_each_reclaim_step():
    v, calls = _vision(fails=2, steps=3)
    assert drive(v._encode("p"))[0] == "rows" and len(calls) == 3


@pytest.mark.parametrize("steps,tries", [(None, 1), (0, 1), (2, 3)])
def test_an_image_encode_with_nothing_left_to_give_back_raises(steps, tries):
    v, calls = _vision(fails=99, steps=steps)
    with pytest.raises(RuntimeError, match="out of memory"):
        drive(v._encode("p"))
    assert len(calls) == tries


def test_drafting_comes_back_after_an_oom_once_requests_passed_and_the_card_has_room(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as be
    free = [0]
    monkeypatch.setattr(be, "_rt", lambda: types.SimpleNamespace(mem_info=lambda: (free[0], 24 << 30), empty_cache=lambda: None))
    monkeypatch.setattr(be._vram, "cached_bytes", lambda: 0)
    hit, never_fit = types.SimpleNamespace(vram_off=False), types.SimpleNamespace(vram_off=True)
    eng = be.BatchGraphEngine.__new__(be.BatchGraphEngine)
    eng.act, eng.stats = {}, {}
    eng.pool = types.SimpleNamespace(sess={1: {"gspec": hit}, 2: {"gspec": never_fit}}, __dict__={})
    eng._drop_arena_graphs = lambda: None
    eng._on_oom()
    assert hit.vram_off and eng.stats["spec_vram_off"] == 1
    free[0] = 8 << 30
    eng._rearm_spec()
    eng._rearm_spec()
    assert hit.vram_off                                                # two finished requests to wait after the first OOM
    free[0] = 0
    eng._rearm_spec()
    assert hit.vram_off                                                # waited, but no room
    free[0] = 8 << 30
    eng._rearm_spec()
    assert not hit.vram_off and never_fit.vram_off                     # a head the binder refused stays off


@pytest.mark.parametrize("rewound, kept, left", [(True, ["new"], ["old"]), (False, ["new", "old"], [])])
def test_a_preempted_prompt_parks_what_its_session_held_when_the_states_are_clean(rewound, kept, left):
    """rewound: the newest leaves and its session goes to host RAM first. Half-written states with no token out: every prompt starts again"""
    pytest.importorskip("torch")
    import collections
    import threading

    from kyojin_core.server import batch_engine as be
    eng = be.BatchGraphEngine.__new__(be.BatchGraphEngine)
    lane = lambda sid, name: types.SimpleNamespace(sid=sid, off=0, s=types.SimpleNamespace(n_gen=0, sid=name, ids=[1] * 40, out=[]))
    old, new = lane(1, "old"), lane(2, "new")
    parked, closed = [], []
    eng.act, eng.stats, eng.sid, eng.cur = {1: old, 2: new}, {}, 0, None
    eng.pool = types.SimpleNamespace(sess={1: {"pos": 30}, 2: {"pos": 30}}, close=closed.append)
    eng.q, eng.cv, eng.log = collections.deque(), threading.Condition(), lambda *_: None
    eng._tap_marks, eng._empty_cache, eng._feed = lambda *a: None, lambda: None, lambda s: s.ids
    eng._park_evicted = lambda ent: parked.append((ent[0], len(ent[1])))
    exc = RuntimeError("CUDA out of memory")
    exc.rewound = rewound
    assert eng._lane_preempt(exc)
    assert [s.sid for s in eng.q] == (kept if rewound else ["old", "new"]) and [sl.s.sid for sl in eng.act.values()] == left
    assert parked == ([(2, 30)] if rewound else []) and eng._oom_hold == 1
