"""CPU-only: a server idle long enough gives the allocator cache back, once (stubbed runtime; no MLX)."""
import pytest

from kyojin_core.backends import mlx_memory as M


class Runtime:
    def __init__(self, held):
        self.held, self.clears = held, 0

    def cache_bytes(self):
        return self.held

    def empty_cache(self):
        self.held, self.clears = 0, self.clears + 1


@pytest.fixture
def rt(monkeypatch):
    r = Runtime(8 << 30)
    monkeypatch.setattr(M, "_rt", lambda: r)
    return r


def test_given_back_once_after_the_quiet_time(rt):
    assert M.idle_give_back(M.IDLE_GIVE_BACK_S - 0.1) == 0 and rt.clears == 0
    assert M.idle_give_back(M.IDLE_GIVE_BACK_S) == 8 << 30
    assert M.idle_give_back(M.IDLE_GIVE_BACK_S + 0.5) == 0 and rt.clears == 1


def test_a_tool_call_keeps_the_cache_and_the_idle_beats_reach_it(rt):
    from kyojin_core.server.engine import KEEP_WARM_S
    assert M.idle_give_back(10.0) == 0 and rt.clears == 0
    assert M.IDLE_GIVE_BACK_S < KEEP_WARM_S


def test_a_small_cache_stays(rt):
    rt.held = M.IDLE_KEEP_BYTES
    assert M.idle_give_back(60.0) == 0 and rt.clears == 0
