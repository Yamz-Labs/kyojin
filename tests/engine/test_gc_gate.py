"""engine/gc_gate: a capture and a garbage collection of another thread never overlap. CPU, no model."""
import gc
import threading

from kyojin_core.engine.gc_gate import no_gc


def test_a_capture_waits_for_a_collection_already_under_way():
    began, go, log = threading.Event(), threading.Event(), []

    class Dead:
        def __del__(self):
            began.set()
            go.wait(5)
            log.append("freed")

    def collect():
        d = Dead()
        d.me = d
        del d
        gc.collect()

    def capture():
        with no_gc():
            log.append("capture")

    a = threading.Thread(target=collect)
    a.start()
    assert began.wait(5)
    b = threading.Thread(target=capture)
    b.start()
    b.join(0.2)
    assert b.is_alive() and log == []
    go.set()
    a.join(5), b.join(5)
    assert log == ["freed", "capture"]


def test_an_explicit_collection_waits_for_the_capture():
    done = threading.Event()
    t = threading.Thread(target=lambda: (gc.collect(), done.set()))
    with no_gc():
        t.start()
        assert not gc.isenabled() and not done.wait(0.2)
    assert done.wait(5) and gc.isenabled()
    t.join(5)
