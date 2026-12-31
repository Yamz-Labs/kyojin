"""Shared live KV-token admission (engine/scheduler): 20 x 200k requests queue under the cap instead of erroring."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.engine import startup
from kyojin_core.engine.scheduler import EngineLifecycleMixin
from kyojin_core.engine.stepper_start import StepperStartMixin


class _Eng(EngineLifecycleMixin):
    def __init__(self):
        self.act = {}
        self.kv_room_bytes, self.kv_per_token_bytes = 4 << 30, 128 << 10      # heavy GQA on a 24 GB GPU


def _req(n=200_000):
    return NS(ids=[0] * n)


def test_20x200k_queue_not_error(monkeypatch):
    monkeypatch.delenv("KYOJIN_MAX_LIVE_KV_TOKENS", raising=False)
    eng, queued, admitted = _Eng(), [_req() for _ in range(20)], 0
    for s in queued:
        if not eng._kv_cap_ok(s):
            continue                                   # stays queued
        eng.act[admitted] = NS(s=s, fed=[])
        admitted += 1
    assert 1 <= admitted < 20 and eng.live_kv_tokens() == admitted * 200_000
    assert eng.live_kv_tokens() <= eng.max_live_kv_tokens() + 200_000
    eng.act.clear()                                    # lanes finish -> the next one is admitted
    assert eng._kv_cap_ok(queued[-1])


def test_env_cap_ignored_uses_measured_memory(monkeypatch):
    monkeypatch.setenv("KYOJIN_MAX_LIVE_KV_TOKENS", "1000")
    assert _budget(4 * GIB, 128 * KIB) == 28672
    monkeypatch.setenv("KYOJIN_MAX_LIVE_KV_TOKENS", "0")
    assert _budget(4 * GIB, 128 * KIB) == 28672


GIB, KIB = 2 ** 30, 1024


def _budget(room, per):
    eng = _Eng()
    eng.kv_room_bytes, eng.kv_per_token_bytes = room, per
    return eng.max_live_kv_tokens()


def test_computed_budget_ds_v41_and_heavy_gqa(monkeypatch):
    monkeypatch.delenv("KYOJIN_MAX_LIVE_KV_TOKENS", raising=False)
    assert _budget(16 * GIB, 1.10 * KIB) > 4_000_000
    assert 25_000 <= _budget(4 * GIB, 128 * KIB) <= 30_000
    assert _budget(0, 0.0) == 0


def test_ds_v41_admits_20x200k_no_cap():
    eng = _Eng()
    eng.kv_room_bytes, eng.kv_per_token_bytes = 16 * GIB, 1.10 * KIB
    for i in range(20):
        s = _req(200_000)
        assert eng._kv_cap_ok(s)
        eng.act[i] = NS(s=s, fed=[])
    assert eng.live_kv_tokens() == 4_000_000


def _lanes(eng, n, tokens):
    eng.act.clear()
    eng.act.update({i: NS(s=_req(tokens), fed=[]) for i in range(n)})


def test_small_room_never_queues_the_ram_planned_lanes():
    eng = _Eng()
    eng.kv_room_bytes, eng.kv_per_token_bytes = int(0.4 * GIB), 1.10 * KIB
    _lanes(eng, 1, 4344)
    assert eng.max_live_kv_tokens() == 8192 and not eng._kv_cap_ok(_req(4123))     # no slot plan: the old floor
    eng.kv_planned_tokens = 8 * 32768                                              # 8 lanes of 32K counted by the slot plan
    for n in (2, 4, 7):
        _lanes(eng, n, 4344)
        assert eng._kv_cap_ok(_req(4123))
    _lanes(eng, 7, 32768)
    assert eng._kv_cap_ok(_req(32768)) and not eng._kv_cap_ok(_req(32769))          # exactly the planned tokens, no more


def test_planned_floor_keeps_the_measured_cap_and_the_uncapped_cases():
    assert _budget(16 * GIB, 1.10 * KIB) > 4_000_000
    for room, per, want in ((16 * GIB, 1.10 * KIB, None), (-GIB, 1.10 * KIB, 0), (0, 0.0, 0), (4 * GIB, 0.0, 0)):
        eng = _Eng()
        eng.kv_room_bytes, eng.kv_per_token_bytes, eng.kv_planned_tokens = room, per, 100_000
        assert eng.max_live_kv_tokens() == (_budget(room, per) if want is None else want)


@pytest.mark.parametrize("slots, need, free, want", [(8, 300 << 20, 20 * GIB, 8 * 32768), (1, 300 << 20, 20 * GIB, 0),
                                                     (8, 0, 20 * GIB, 0), (8, 300 << 20, None, 0)])
def test_slot_plan_sets_the_planned_tokens_only_from_a_ram_plan(monkeypatch, slots, need, free, want):
    monkeypatch.setattr(startup, "plan_batch", lambda **k: NS(slots=slots, pf_full=False, n_snaps=8, snap_budget=None))
    eng = StepperStartMixin.__new__(StepperStartMixin)
    eng._wave_mod = lambda: NS(mode=lambda: "auto", pf_chunk=lambda e: 1024)
    eng.st, eng.batch_unsafe, eng._has_device = NS(rebuild=1, ex=1), False, lambda: True
    eng._measured_state_bytes, eng._cfg, eng._state_cap, eng._graph_states = 1 << 20, {}, 33000, {}
    eng._read_memory = lambda *a: (100 * GIB, free, 2 * GIB)
    eng.memory = NS(lane_kv_bytes=lambda *a, **k: 1 << 20, _ram_bytes=lambda: 256 * GIB)
    eng._lane_need, eng.ctx, eng._req_slots, eng._budget, eng.chunk_override = need, 32768, 8, None, 4096
    eng._pf_transient, eng._pf_static, eng._pf_explicit_piece, eng.runtime_key, eng.log = None, True, None, "mlx", print
    eng._configure_batch_and_pc()
    assert eng.kv_planned_tokens == want
