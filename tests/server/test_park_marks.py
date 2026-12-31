# SPDX-License-Identifier: MIT
"""A conversation that comes back after an edit, or after it lost its session, starts from the longest prefix the engine read of it."""
import time

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.test_prefix_lead_marks import OPEN, SYS, RingEx, RingPool, ref, user  # noqa: E402


class SlowPool(RingPool):
    def decode_round(self, *a, **k):
        time.sleep(0.01)                                              # the writers are still writing when the next request comes
        return super().decode_round(*a, **k)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr(BatchGraphEngine, "PARK_LEAST", 100)
    monkeypatch.setattr(RingEx, "rope_delta", 0, raising=False)       # the real Executor has it; the park reads it
    made = []

    def build(slots=2, pool=RingPool):
        eng = BatchGraphEngine(pool(slots), ctx=512, slots=slots, log=lambda *a: None)
        eng.start()
        made.append(eng)
        return eng
    yield build
    for e in made:
        e.stop()


def send(eng, segs, n=4):
    """a chat whose template cuts after every message: (its tokens, the handle)"""
    ids, cuts = [], []
    for s in segs:
        ids += s
        cuts.append(len(ids))
    return ids + OPEN, eng.submit(ids + OPEN, max_new=n, cuts=tuple(cuts), stop_ids=())


def end(h):
    toks = []
    while (e := h.events.get(timeout=20))[0] != "done":
        if e[0] == "tok":
            toks.append(e[1])
    return toks, e[2]["cached_tokens"]


def test_a_sub_agent_forks_a_writing_agent_when_the_only_kept_session_shares_less(engine):
    """every session taken (two writers, the idle single session, one kept chat that shares the system prompt alone): the kept chat gives its place"""
    eng = engine(3, SlowPool)
    end(send(eng, [user(9, 9, 60)])[1])                               # another agent's chat: the single session stays on it
    history = [SYS, user(1, 1, 60), user(2, 2, 60)]
    writers = [send(eng, history, 200), send(eng, [SYS, user(3, 3, 50)], 200)]
    end(send(eng, [SYS, user(4, 4, 20)], 3)[1])
    time.sleep(0.1)
    assert len(eng.pool.sess) == eng.pool.max_sessions and len(eng.act) == 2 and len(eng.kept) == 2
    ids, h = send(eng, history + [user(5, 5)])
    toks, cached = end(h)
    assert cached == sum(map(len, history)) and toks == ref(ids, 4)
    assert all(end(w)[0] == ref(p, 200) for p, w in writers)


TURNS = [user(k, k, 40) for k in range(1, 6)]


@pytest.mark.parametrize("edited, shared", [
    ([SYS, *TURNS[:4], user(8, 8)], 5),                                # the last message
    ([SYS, *TURNS[:2], user(8, 8)], 3),                                # two turns back
    ([SYS, *TURNS[:2], *TURNS[3:]], 3),                                # a tool result taken out of the history
])
def test_an_edited_chat_that_lost_its_session_goes_on_from_the_edit(engine, edited, shared):
    eng = engine()
    for k in range(1, 6):
        end(send(eng, [SYS, *TURNS[:k]])[1])
    for k in range(4):                                                # other agents take every session
        end(send(eng, [user(20 + k, 7 * k, 150)])[1])
    assert eng.stats["pc_park_evict"] >= 1
    ids, h = send(eng, edited)
    toks, cached = end(h)
    assert cached == sum(map(len, edited[:shared])) and toks == ref(ids, 4)
    for k in range(4):
        end(send(eng, [user(30 + k, 7 * k + 1, 150)])[1])
    again = [*edited[:2], user(6, 6)]                                 # evicted a second time, edited further back
    ids, h = send(eng, again)
    toks, cached = end(h)
    assert cached == sum(map(len, again[:2])) and toks == ref(ids, 4)


def test_the_index_rows_of_a_chat_that_comes_back_are_on_the_card_once(engine, monkeypatch):
    """a static token index (one row per token, 14 KiB on Nemotron Nano): a mark views the session's rows, and still does after a stay in host RAM"""
    from tests.server import test_view_marks_shared_document as D
    monkeypatch.setattr(D.IndexEx, "rope_delta", 0, raising=False)
    eng = engine(2, D.IndexPool)
    for k in range(1, 6):
        end(send(eng, [SYS, *TURNS[:k]])[1])
    for k in range(4):
        end(send(eng, [user(20 + k, 7 * k, 150)])[1])
    entry = max(eng.park.held, key=lambda e: len(e[0]))
    rows, one = len(SYS) + 200, D.D * 4
    assert len(entry[1]) == 6 and entry[3] == rows * one + 6 * 4      # the index rows once, six recurrent states of one float
    ids, h = send(eng, [SYS, *TURNS, user(8, 8)])
    toks, cached = end(h)
    assert cached == rows and toks == D.ref(ids, 4)
    sess = next(s for s in eng.pool.sess.values() if s.get("psnap") and len(s["psnap"][0]) == len(ids) - len(OPEN))
    live, leads = sess["ex"].state["idx"]["ikbuf"], sess["lead_snaps"]
    assert len(leads) >= 6 and {e[1]["idx"][-1]["ikbuf"].data_ptr() for e in leads} == {live.data_ptr()}
    ids, h = send(eng, [SYS, *TURNS[:2], user(8, 8)])                 # and they are the right rows
    toks, cached = end(h)
    assert cached == len(SYS) + 80 and toks == D.ref(ids, 4)
