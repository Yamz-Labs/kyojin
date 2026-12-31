"""warm-up settle loops are bounded: a GraphFn handle that never replays must not spin forever"""
import signal

import pytest
pytest.importorskip("torch")
from kyojin_core.spec.heads.mtp_gqa import WARMUP_MAX_STEPS, settle_warmup


class _Never:
    def __init__(self):
        self._eager_keys = set()
        self.n = 0

    def key_fn(self):
        return ("k", 0)

    def settled(self):
        return self.n_replay > 0 or self.key_fn() in self._eager_keys

    n_replay = 0


def _guard(sec=5):
    def boom(*a):
        raise TimeoutError("settle_warmup spun")
    signal.signal(signal.SIGALRM, boom)
    signal.alarm(sec)


def test_never_settling_handle_is_bounded_then_eager():
    _guard()
    h, calls = _Never(), []
    assert settle_warmup(lambda: calls.append(1), lambda: h, "t") is False
    signal.alarm(0)
    assert len(calls) == WARMUP_MAX_STEPS and h.settled()


def test_settles_after_replay_stops_early():
    h, calls = _Never(), []
    def step():
        calls.append(1)
        if len(calls) == 3:
            h.n_replay = 1
    assert settle_warmup(step, lambda: h, "t") is True and len(calls) == 3


def test_missing_entry_is_eager_chain_and_first_step_runs():
    calls = []
    assert settle_warmup(lambda: calls.append(1), lambda: None, "t", first=True) is True and len(calls) == 1
    assert settle_warmup(lambda: calls.append(1), lambda: None, "t") is True and len(calls) == 1
