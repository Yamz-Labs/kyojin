"""The engine thread hands its events to one relay thread (engine/request.relay) instead of waking a client thread per user and round."""
import queue
import threading

import pytest

pytest.importorskip("torch")

from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.test_batch_engine import BPool  # noqa: E402


def _drain(h):
    ev = [h.events.get(timeout=30)]
    while ev[-1][0] == "tok":
        ev.append(h.events.get(timeout=30))
    return ev


def _putters(monkeypatch):
    """the threads that put an event on a client's queue"""
    by, put = set(), queue.Queue.put

    def seen(self, item, *a, **k):
        if isinstance(item, tuple) and item and item[0] in ("tok", "done"):
            by.add(threading.current_thread())
        return put(self, item, *a, **k)
    monkeypatch.setattr(queue.Queue, "put", seen)
    return by


def test_the_engine_thread_wakes_no_client(monkeypatch):
    by = _putters(monkeypatch)
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=512, slots=4, log=lambda *a: None)
    eng.start()
    try:
        hs = [eng.submit([5, 6, 7 + i], max_new=20, stop_ids=()) for i in range(4)]
        got = [_drain(h) for h in hs]
        thread = eng._thread
    finally:
        eng.stop()
    for h, ev in zip(hs, got):                               # every token once, in order, then the end
        assert [t for _, t in ev[:-1]] == h.session.out and len(h.session.out) == 20 and ev[-1][:2] == ("done", "length")
    assert by and thread not in by


def test_an_engine_stepped_by_its_caller_puts_at_once(monkeypatch):
    by = _putters(monkeypatch)
    eng = BatchGraphEngine(BPool(2, 0.0), ctx=512, slots=2, log=lambda *a: None)
    h = eng.submit([5, 6, 7], max_new=3, stop_ids=())
    h.session.push(9)
    assert h.events.get_nowait() == ("tok", 9) and by == {threading.current_thread()}
