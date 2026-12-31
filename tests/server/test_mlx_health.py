"""/health of an MLX engine right after start-up: the memory figures, and which drafter serves. A toy pack on CPU."""
import pytest

pytest.importorskip("mlx.core")

from kyojin_core.engine import warmup  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402
from tests.server.test_mlx_engine_smoke import CAP, CHUNK, _stepper  # noqa: E402


class NextToken:
    """a drafter, by name only"""


def test_status_has_memory_and_drafter_at_start(monkeypatch):
    monkeypatch.setattr(warmup, "mem_snapshot", lambda rt: {"total_memory_gb": 64.0})
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=lambda *a: None, chunk=CHUNK, slots=1)
    eng._load()
    eng._warm = lambda: None                                  # no warm-up request: none leaves a lane, which would publish them too
    eng._warm_up()
    out = eng.status()
    assert out["total_memory_gb"] == 64.0
    assert "drafter" in out and out["drafter"] is None
    eng.drafter = NextToken()
    assert eng.status()["drafter"] == "NextToken"
