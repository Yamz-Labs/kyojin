# SPDX-License-Identifier: MIT
"""server.engine.Engine: the request side shared by BatchGraphEngine and MlxEngine (no engine thread, no device)."""
import threading

import pytest

from kyojin_core.engine.lanes import is_oom
from kyojin_core.server.engine import Engine


class Eng(Engine):
    nslots = 4                                                         # a free seat for the queue (one slot: no company)

    def __init__(self, ctx=100):
        self.ctx = ctx
        self._init_admission()

    def slot_erase(self) -> int:
        return 7


def done(h):
    ev = []
    while not h.events.empty():
        ev.append(h.events.get_nowait())
    return [e for e in ev if e[0] == "done"]


def test_submit_checks_and_queues_fifo():
    e = Eng(ctx=100)
    for bad, kw in (([], {}), (list(range(100)), {}), ([1, 2], {"vl": [object()], "real_ids": [1]})):
        with pytest.raises(ValueError):
            e.submit(bad, **kw)
    h1, h2 = e.submit([1, 2, 3], max_new=1000, cuts=(2, 9, 0, 2)), e.submit([4], max_new=-5)
    assert [s.ids for s in e.q] == [[1, 2, 3], [4]] and h1.session.max_new == 96 and h2.session.max_new == 0
    assert h1.session.cuts == (2,) and h1.session.sid < h2.session.sid
    e.load_error = "boom"
    with pytest.raises(RuntimeError):
        e.submit([1])


def test_wake_ends_cancelled_queued_requests_only():
    e = Eng()
    h1, h2 = e.submit([1]), e.submit([2])
    h1.cancelled.set()
    e.wake()
    assert [s.ids for s in e.q] == [[2]] and done(h1)[0][1] == "cancelled" and done(h2) == []
    assert e.stats["finished_cancelled"] == 1


def test_shutdown_ends_queued_and_live_once_then_runs_ctl():
    e = Eng()
    h1, h2 = e.submit([1]), e.submit([2])
    live = e.q.popleft()
    ran = []
    e.ctl.append(type("X", (), {"run": lambda self: ran.append(1)})())
    e._shutdown([live])
    e._finish(live, "error")                                          # one terminal event per request
    assert [d[1] for d in done(h1) + done(h2)] == ["shutdown", "shutdown"] and not e.q and ran == [1]


def test_step_failed_template_ends_what_is_in_flight_and_recovers():
    """no cleanup of its own (or one that raises): the lanes (_drop_live) and cur end 'error' / 'memory' once, the queue stays, _recover runs"""
    e = Eng()
    e.log, rec = (lambda *a: None), []
    e._recover = lambda: rec.append(1)
    hs = [e.submit([i]) for i in range(4)]
    a, b, c = (e.q.popleft() for _ in range(3))
    e._drop_live, e.cur = (lambda: [a, b]), c
    e._finish(b, "stop")                                              # already ended: its event stays
    e._step_failed(RuntimeError("bug"))
    assert [done(h)[0][1] for h in hs[:3]] == ["error", "stop", "error"] and done(hs[3]) == [] and len(e.q) == 1
    assert e.cur is None and rec == [1]
    d = e.submit([9])
    e.cur = e.q.pop()

    def cleanup(exc):
        raise MemoryError("out of memory")                            # the engine's own cleanup fails too
    e._drop_live, e._fail_live = (lambda: []), cleanup
    e._step_failed(RuntimeError("x"))
    assert done(d)[0][1] == "memory" and rec == [1, 1]


def test_rates_by_decode_path():
    e = Eng()
    h = e.submit(list(range(80)), max_new=50)
    s = h.session
    s.t_start, s.t_first, s.n_gen = s.t_submit, s.t_submit + 0.1, 21
    import time
    real = time.perf_counter
    time.perf_counter = lambda: s.t_first + 1.0
    try:
        e._finish(s, "stop", {"spec_rounds": 3})
    finally:
        time.perf_counter = real
    assert e.rates["prefill"] == pytest.approx(800.0) and e.rates["spec"] == pytest.approx(20.0) and e.rates["gen"] == 21
    h2 = e.submit(list(range(80)), max_new=50)
    h2.session.decode_path = None                                     # had company: no decode rate
    h2.session.t_start, h2.session.t_first, h2.session.n_gen = 1.0, 2.0, 30
    e._finish(h2.session, "length", {"spec_rounds": 3})
    assert "plain" not in e.rates and e.rates["spec"] == pytest.approx(20.0)


def test_reset_prefix_cache_without_thread():
    e = Eng()
    assert e.reset_prefix_cache() == {"ram_tokens": 7, "disk_files": 0} and e.stats["prefix_cache_resets"] == 1


def test_company_rule_torch_and_mlx_count(monkeypatch):
    """one scheduler rule, the queue's count: torch (company_min None = batch_min(), 3), MLX (company_min 2)."""
    monkeypatch.setenv("KYOJIN_BATCH_MIN", "3")                        # the count alone (the rate rule: test_rate_driven_handover)
    e = Eng()
    assert not e._company()
    e.submit([1])
    assert not e._company()                                            # 1 queued + the lone one = 2 < 3
    e.submit([2])
    assert e._company()
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 1)
    assert Eng()._company()                                            # batch_min 1: never alone
    m = Eng()
    m.company_min = 2
    assert not m._company()
    m.submit([9])
    assert m._company()


def test_one_slot_has_no_company_whatever_the_queue():
    e = Eng()
    e.nslots, e.company_min = 1, 2
    for i in range(8):
        e.submit([i + 1])
    assert not e._company()                                            # nobody can join: the lone request keeps its drafter
    e.nslots = 2
    assert e._company()


def test_wait_work_returns_on_queue_or_busy():
    e = Eng()
    e.log = lambda *a: None
    e.submit([1])
    with e.cv:
        e._wait_work()                                                 # a queued request: no wait
    e.q.clear()
    with e.cv:
        e._wait_work(lambda: True)                                     # the engine's own work: no wait


def test_an_idle_engine_beats_with_the_lock_free_and_not_for_ever(monkeypatch):
    """the device of an idle engine is kept ready for KEEP_WARM_S; a request submitted during a beat is served right after it"""
    from kyojin_core.server import engine as E
    monkeypatch.setattr(E, "IDLE_BEAT_S", 0.001)
    e, beats = Eng(), []
    e.log = print

    def beat(idle_s):
        beats.append(idle_s)
        t = threading.Thread(target=e.submit, args=([1],))             # another thread takes the lock: it is free here
        t.start()
        t.join(10)
        assert not t.is_alive()
    e._idle_beat = beat
    with e.cv:
        e._wait_work()
    assert len(beats) == 1 and beats[0] > 0 and len(e.q) == 1

    e.q.clear()
    monkeypatch.setattr(E, "KEEP_WARM_S", 0.0)
    threading.Timer(0.03, e.submit, args=([1],)).start()
    with e.cv:
        e._wait_work()
    assert len(beats) == 1                                             # idle for longer than that: the device may rest


def test_an_idle_engine_starts_the_requests_that_arrive_together_together(monkeypatch):
    """a request still being tokenized in its HTTP thread is waited for, up to a bound; one user alone never waits"""
    from kyojin_core.server import engine as E
    e = Eng()
    e.nslots, waits, wait = 4, [], e.cv.wait
    monkeypatch.setattr(e.cv, "wait", lambda t: (waits.append(t), wait(t))[1])

    def gathered():
        waits.clear()
        with e.cv:
            e._gather()
        n = len(e.q)
        e.q.clear()
        return n
    e.submit([1])
    assert gathered() == 1 and max(waits) < 0.01                     # a new server knows nobody yet: a moment, once
    e.submit([1])
    assert gathered() == 1 and not waits                               # nobody else: no wait at all

    monkeypatch.setattr(E, "GATHER_S", 20.0)                           # a loaded test machine never reaches the bound here
    in_scope, go = threading.Event(), threading.Event()

    def client():
        with e.request_scope():
            in_scope.set()
            go.wait(10)
            e.submit([2])
            assert threading.get_ident() not in e._entering            # queued: nobody waits for its reply
    t = threading.Thread(target=client)
    t.start()
    assert in_scope.wait(10)
    e.submit([1])
    threading.Timer(0.02, go.set).start()
    assert gathered() == 2 and waits
    t.join()

    monkeypatch.setattr(E, "GATHER_S", 0.01)
    e.submit([1])
    e._entering.add(-1)                                                # a client that never finishes its request holds nobody past the bound
    assert gathered() == 1 and waits


def test_is_oom_one_rule_for_every_backend():
    class OutOfMemoryError(RuntimeError):                              # torch.cuda.OutOfMemoryError, matched by name (no framework import)
        pass
    assert is_oom(OutOfMemoryError("x")) and is_oom(RuntimeError("HIP out of memory"))
    assert is_oom(RuntimeError("[metal::malloc] Unable to allocate")) and is_oom(RuntimeError("Insufficient Memory (00000008)"))
    assert not is_oom(RuntimeError("[metal::malloc] Resource limit"))   # a buffer-handle count, handled by is_handle_limit
    assert not is_oom(ValueError("bad prompt"))
