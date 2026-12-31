"""batch_engine budgets: a ROCm build defaults to caps.prefill_rows (2048) rows per mixed step and prefill tick, elsewhere 512 / backend rules;
env always wins. A 'rocm' backend only exists on a HIP torch build, so the ROCm cases set torch.version.hip."""
import pytest

pytest.importorskip("torch")
from kyojin_core.server import batch_engine as B


class _Be:
    def __init__(self, kind):
        self.device_kind = kind
        self.prefill_chunk = None


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv("KYOJIN_PREFILL_BUDGET", raising=False)
    return monkeypatch


def _hip(monkeypatch, v):
    import torch
    monkeypatch.setattr(torch.version, "hip", v, raising=False)


def test_rocm_backend_defaults(no_env):
    _hip(no_env, "7.13")
    _mem(no_env, 8.0)
    assert B.mix_budget(_Be("rocm")) == 2048
    assert B.prefill_budget(_Be("rocm")) == 8192


def test_hip_torch_defaults(no_env):
    _hip(no_env, "7.13")
    _mem(no_env, 8.0)
    assert B.mix_budget() == 2048
    assert B.prefill_budget() == 8192


def test_non_rocm_mix_default(no_env):
    _hip(no_env, None)
    assert B.mix_budget(_Be("cuda")) == 512
    assert B.mix_budget() == 512


def test_env_wins(no_env):
    _hip(no_env, "7.13")
    no_env.setenv("KYOJIN_PREFILL_BUDGET", "512")
    assert B.prefill_budget(_Be("rocm")) == 512


def _mem(monkeypatch, free_gib, reserved=0.0, alloc=0.0):
    import torch
    g = 2 ** 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(free_gib * g), 120 * g))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: int(reserved * g))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: int(alloc * g))


def test_solo_chunk_8192_when_memory_free_mix_untouched(no_env):
    _hip(no_env, "7.13")
    _mem(no_env, 12.0)
    assert B.prefill_budget(_Be("rocm")) == 8192
    assert B.mix_budget(_Be("rocm")) == 2048


def test_solo_chunk_falls_back_when_tight(no_env):
    _hip(no_env, "7.13")
    _mem(no_env, 1.0)
    assert B.prefill_budget(_Be("rocm")) == 2048
    _mem(no_env, 2.0)
    assert B.prefill_budget(_Be("rocm")) == 4096
    _mem(no_env, 1.0, reserved=3.0)                  # torch cache counts as headroom: 4 GiB -> 8192
    assert B.prefill_budget(_Be("rocm")) == 8192
    no_env.setenv("KYOJIN_PREFILL_BUDGET", "512")
    assert B.prefill_budget(_Be("rocm")) == 512


def test_a_measured_pass_is_bounded_by_its_bytes_not_by_the_guess(no_env):
    """a 24 GiB card with 3 GiB free: 1024 rows until the bytes per row of a pass are known, then what fits in the free memory, up to the full pass"""
    from types import SimpleNamespace as NS
    import torch
    _hip(no_env, None)
    _mem(no_env, 3.0)
    no_env.setattr(torch.cuda, "mem_get_info", lambda *a: (3 << 30, 24 << 30))
    no_env.setattr(B._rt(), "accel", lambda *a: True)
    eng = object.__new__(B.BatchGraphEngine)
    eng.pool, eng.stats, eng._step_base = NS(be=_Be("cuda"), sess={}), {}, 0.0
    from kyojin_core.engine.prefix_cache import PrefixCache
    eng.prefix = PrefixCache(None, 0, 0)
    eng.cur, eng.sid, eng.kept = None, 0, []                        # no session a cut pass could take the room of
    eng._batch_act = ()                                               # no lane: nothing waits for a pass
    for per_row, lo, hi in ((0.0, 1024, 1024), (2 ** 18, 2048, 2048), (2 ** 21, 512, 1500)):
        eng._row_bytes = per_row
        assert lo <= eng._mix_rows([], 512) <= hi, per_row
    assert B.prefill_budget(_Be("cuda")) == 1024                      # a caller without a measured cap keeps the guess
