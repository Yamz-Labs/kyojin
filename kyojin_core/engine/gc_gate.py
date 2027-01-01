"""No Python garbage collection runs while a graph is being captured, on any thread.

A collection may free a dead graph. On ROCm its destructor synchronizes the device, which is refused while any stream captures: it throws, and a
destructor that throws ends the process. gc.disable() alone does not stop a collection another thread has already begun (it can lose the GIL half-way)
nor an explicit gc.collect(). So a collection holds the gate from start to end, and so does a capture: each waits for the other."""
import contextlib
import gc
import threading

_GATE = threading.RLock()                                          # re-entrant: a collection of the capturing thread itself does not wait


def _on_gc(phase, info):
    _GATE.acquire() if phase == "start" else _GATE.release()


gc.callbacks.append(_on_gc)


@contextlib.contextmanager
def no_gc():
    was = gc.isenabled()
    gc.disable()
    try:
        with _GATE:
            yield
    finally:
        if was:
            gc.enable()
