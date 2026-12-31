"""One serving engine, two steppers: the same multi-session scenario runs on the torch engine (fake pool) and the MLX engine (fake
stepper), and the request lifecycle it goes through is the same code (server/engine.Engine, engine/tick.Tick), not two copies."""
import threading

import pytest

pytest.importorskip("torch")
pytest.importorskip("mlx.core")

from kyojin_core.engine.tick import Tick  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.engine import Engine  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402

from tests.server.test_batch_engine import BPool  # noqa: E402
from tests.server.test_mlx_engine import FakeStepper  # noqa: E402

SHARED = ("run", "_serve_loop", "_guarded_step", "_drain", "_step", "_admit", "_step_failed", "_err", "_take_live", "_end_live",
          "run_exclusive", "submit")


def make(kind):
    if kind == "torch":
        return BatchGraphEngine(BPool(4, 0.002), ctx=512, slots=4, log=lambda *a: None)
    return MlxEngine(lambda: FakeStepper(delay=0.002), ctx=64, pick=lambda lg: lg, log=lambda *a: None)


def done(h):
    while (ev := h.events.get(timeout=20))[0] != "done":
        pass
    return ev[1]


def test_the_request_lifecycle_is_one_body():
    for name in SHARED:
        assert getattr(BatchGraphEngine, name) is getattr(MlxEngine, name) is getattr(Engine, name), name
    for cls in (BatchGraphEngine, MlxEngine):                           # the tick's steps are Tick's on both
        assert cls._tick_mixed is Tick._tick_mixed and cls._tick_prefill is Tick._tick_prefill and cls._advance is Tick._advance


@pytest.mark.parametrize("kind", ["torch", "mlx"])
@pytest.mark.parametrize("error,reason,stat", [(RuntimeError("boom"), "error", "errors"),
                                               (RuntimeError("out of memory"), "memory", "oom")])
def test_sessions_cancel_failed_step_and_serve_on(kind, error, reason, stat):
    eng = make(kind)
    eng.start()
    assert eng.ready.wait(20) and eng.alive()
    try:
        hs = [eng.submit([3 + i, 5, 7], max_new=6) for i in range(3)]
        assert [done(h) for h in hs] == ["length"] * 3

        gate, tick, armed = threading.Event(), eng._tick, {"on": True}

        def failing_tick():
            tick()
            if armed["on"] and gate.is_set():
                armed["on"] = False
                raise error
        eng._tick = failing_tick
        a = eng.submit([11, 12, 13], max_new=40)
        gone = eng.submit([21, 22], max_new=40)
        gone.cancelled.set()
        eng.wake()
        a.events.get(timeout=20)                                       # its first token: in flight
        gate.set()
        assert done(a) == reason and done(gone) == "cancelled"
        assert eng.stats[stat] >= 1
        assert done(eng.submit([31, 32, 33], max_new=5)) == "length" and eng.alive()
    finally:
        eng.stop()


def test_tick_hooks_of_the_drafted_prompt_pass_are_not_taken():
    """tick's hooks are resolved by name on the engine classes: a slot mixin with the same name would answer them"""
    from kyojin_core.engine.scheduler import UnifiedRoundMixin
    for name, owners in (("_wait_prompts", {Tick, BatchGraphEngine}), ("_drafting", {Tick, UnifiedRoundMixin})):
        assert {c for c in BatchGraphEngine.__mro__ if name in vars(c)} == owners
