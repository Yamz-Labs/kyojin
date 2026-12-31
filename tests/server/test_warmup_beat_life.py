"""The warm-up heartbeat reads the serving thread's stack; it must not keep the frame until its next beat: the locals of the sampled call (one whole layer
of an 8K-row warm prompt, about 1 GiB) then outlive the call and raise the load peak."""
import time
import types
import weakref

from kyojin_core.server import engine as E


class Value:
    pass


def test_the_heartbeat_does_not_keep_the_sampled_frame(monkeypatch):
    monkeypatch.setattr(E, "WARMUP_BEAT_S", 0.3)
    lines, refs, alive = [], [], []

    def layer():
        held = Value()
        refs.append(weakref.ref(held))
        end = time.time() + 5
        while not lines and time.time() < end:                         # the beat samples this frame
            time.sleep(0.005)

    def body():
        layer()
        time.sleep(0.05)                                               # the beat now waits for its next turn
        alive.append(refs[0]() is not None)
    cls = next(c for c in vars(E).values() if isinstance(c, type) and "warmup" in vars(c))
    cls.warmup(types.SimpleNamespace(warm_ids=[1], log=lines.append, thread_name="t", _warmup_body=body))
    assert lines and "layer" in lines[0]
    assert alive == [False], "a value of the sampled call outlived it"
