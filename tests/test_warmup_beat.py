import time
from types import SimpleNamespace

from kyojin_core.server import engine as admission
import pytest

pytest.importorskip("torch")
from kyojin_core.server.batch_engine import BatchGraphEngine


def test_warmup_heartbeat_names_the_stuck_frame(monkeypatch):
    monkeypatch.setattr(admission, "WARMUP_BEAT_S", 0.05)
    logs = []
    e = BatchGraphEngine.__new__(BatchGraphEngine)
    e.warm_ids = [1]
    e.log = logs.append
    e.thread_name = "graph engine"

    def slow_capture():
        time.sleep(0.3)

    e._warmup_body = slow_capture
    BatchGraphEngine.warmup(e)
    assert any("still running" in m and "slow_capture" in m for m in logs), logs


def test_both_engines_share_the_warmup_template(monkeypatch):
    from kyojin_core.engine.stepper_start import StepperStartMixin
    from kyojin_core.server.engine import Engine
    from kyojin_core.server.mlx_engine import MlxEngine
    assert "warmup" not in vars(MlxEngine) and "warmup" in vars(Engine)
    ran = []                                               # the torch engine sizes its page tables for the ceiling to come, then the template runs
    monkeypatch.setattr(Engine, "warmup", lambda self: ran.append(self.pool.page_ctx))
    e = BatchGraphEngine.__new__(BatchGraphEngine)
    e.ceiling, e.pool = (None, None, 100_000), SimpleNamespace(page_ctx=None)
    e.warmup()
    assert ran == [100_000]
    assert "_warmup_body" in vars(BatchGraphEngine) and "_warmup_body" in vars(StepperStartMixin)
