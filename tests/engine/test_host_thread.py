"""The engine thread's priority as the start-up log gives it: read from the kernel, so a process the system holds below user-initiated shows."""
import sys
import threading

from kyojin_core.engine import host_thread
from kyojin_core.server.engine import Engine


def test_priority_is_read_from_the_kernel_and_asking_never_lowers_it():
    seen = []

    def run():                                                      # a thread of its own: the test runner's is left as it was
        seen.extend([host_thread.priority(), host_thread.foreground(), host_thread.priority()])
    t = threading.Thread(target=run)
    t.start()
    t.join()
    before, asked, after = seen
    if sys.platform != "darwin":
        assert (before, asked, after) == (None, False, None)
    else:
        assert asked and 0 < before <= after


def test_an_engine_starts_and_its_log_says_what_its_thread_got():
    lines = []

    class Bare(Engine):
        def __init__(self):
            self.ctx, self.warm_ids = 64, []
            self._init_admission()
            self.log = lambda *a: lines.append(" ".join(map(str, a)))

    eng = Bare()
    eng.start()
    assert eng.ready.wait(10) and eng.load_error is None and eng.alive()
    eng.stop()
    assert any("foreground()=" in ln and "thread priority" in ln for ln in lines) == (sys.platform == "darwin"), lines
