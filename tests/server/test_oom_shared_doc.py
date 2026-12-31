# SPDX-License-Identifier: MIT
"""8 users on one 134K document, a 24 GB card: closed sessions stayed on it through the last plain round's graphs, a parked state did not fit, its host
copy was lost with the failed restore and the prompt was read again from 0."""
import gc
import weakref
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
from kyojin_core.engine import kv_disk_adapters as K  # noqa: E402
from kyojin_core.engine.host_park import HostPark  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402


class OutOfMemoryError(RuntimeError):
    pass


class Card:
    """a fake allocator: `room` units, one restore takes `need`"""

    def __init__(self, room, need=2):
        self.room, self.need = room, need

    def take(self):
        if self.room < self.need:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 66.00 MiB")
        self.room -= self.need


class Ex:
    pass


def test_a_closed_session_is_not_held_by_the_last_plain_round():
    pool = SessionPool.__new__(SessionPool)
    exs = {i: Ex() for i in (1, 2, 3)}
    pool.sess, pool._last_taps = {i: {"ex": ex} for i, ex in exs.items()}, {}
    waits = []
    pool._plain = ((1, 2), [SimpleNamespace(execs=[exs[1], exs[2]], o=SimpleNamespace(synchronize=lambda: waits.append(pool._plain is not None)))])
    dead = [weakref.ref(exs[i]) for i in (1, 2)]
    exs.clear()
    pool.close(3)
    assert pool._plain is not None and not waits                       # another session: the round's graphs stay
    pool.close(1)
    pool.close(2)
    gc.collect()
    assert pool._plain is None and [r() for r in dead] == [None, None]
    assert waits == [True]                                             # once, before they go: a step launched ahead may run on them


def _restore(card, room, error=None):
    ids, logs = list(range(41)), []
    park = HostPark(log=lambda *_: None)
    park.held.append((ids[:40], [(40, {})], True, 1, {}))

    def write(_tree, _extras, n):
        if error is not None:
            raise error
        card.take()
        park.restored({"ex": SimpleNamespace(state={})}, ids, n, None)
        return True
    n = K.restore_checkpoint(park, ids, 0, write, lambda: None, log=logs.append, room=room)[0]
    return n, park, logs


def test_a_restore_that_does_not_fit_runs_again_after_room():
    card, asked = Card(1), []

    def room():
        asked.append(1)
        card.room += 2
    n, park, logs = _restore(card, room)
    assert n == 40 and asked == [1] and len(park) == 1                 # shared: it stays parked
    assert "kv-park: restore failed" in logs[0] and "run again" in logs[0] and "restored 40" in logs[1]


def test_a_restore_that_fits_asks_for_nothing():
    n, park, logs = _restore(Card(2), lambda: pytest.fail("room asked"))
    assert n == 40 and len(park) == 1 and len(logs) == 1


def test_a_restore_that_never_fits_keeps_the_host_copy():
    asked = []
    n, park, logs = _restore(Card(1), lambda: asked.append(1))
    assert n == 0 and asked == [1] and len(park) == 1 and "full prefill" in logs[-1]


@pytest.mark.parametrize("room, error", [(None, None), (lambda: pytest.fail("room asked"), ValueError("bad tree"))])
def test_no_second_run_without_room_or_for_another_error(room, error):
    n, park, logs = _restore(Card(1), room, error)
    assert n == 0 and len(park) == (error is None) and len(logs) == 1 and "full prefill" in logs[0]     # out of memory keeps it, a bad tree does not


def _engine(act, cur):
    did = []
    names = ("_free_spec_graphs", "_free_retained", "_reset_session", "_reclaim_dead", "_clear_batch_graphs")
    eng = SimpleNamespace(sid=1, act=act, cur=cur, _bump=did.append, log=lambda *_: None, pool=SimpleNamespace(_plain=1),
                          **{k: (lambda k=k: did.append(k)) for k in names})
    eng._drop_idle_solo = lambda: BatchGraphEngine._drop_idle_solo(eng)
    return eng, did


@pytest.mark.parametrize("sid, act, cur, reset", [(7, {}, None, True), (1, {}, None, False), (7, {1: 0}, None, False), (7, {}, "request", False)])
def test_room_for_a_restore_spares_the_session_in_use(sid, act, cur, reset):
    eng, did = _engine(act, cur)
    BatchGraphEngine._room_for_restore(eng, sid)
    assert did == ["_free_spec_graphs", "_free_retained", *(["_reset_session"] if reset else []), "_reclaim_dead", "restore_retry"]


@pytest.mark.parametrize("act, cur, reset", [({7: 0}, None, True), ({1: 0}, None, False), ({7: 0}, "request", False)])
def test_a_pass_that_runs_again_has_the_idle_single_sessions_memory(act, cur, reset):
    """32K x 8: seven lanes decoding, the idle single session held a whole state through the retry and all seven requests were lost"""
    eng, did = _engine(act, cur)
    BatchGraphEngine._free_for_retry(eng)
    assert ("_reset_session" in did) is reset and eng.pool._plain is None
    assert not reset or did.index("_reset_session") > did.index("_free_retained")       # its conversation is parked first


def test_a_second_run_that_finds_nothing_leaves_no_prefix():
    """the state was reset by the failed restore: the prefix reached before it is gone too"""
    park = HostPark(log=lambda *_: None)
    park.held.append((list(range(40)), [(40, {})], True, 1, {}))

    def write(*_):
        raise OutOfMemoryError("CUDA out of memory")
    got = K.restore_checkpoint(park, list(range(41)), 8, write, lambda: None, log=lambda *_: None, room=park.held.clear)
    assert got == (0, None)
