"""Total live KV-token admission cap from the measured KV budget, one rule for both engines: fake lanes, no mlx."""
from types import SimpleNamespace as NS

from kyojin_core.engine.lanes import LaneSet
import pytest

pytest.importorskip("torch")
from kyojin_core.server.batch_engine import BatchGraphEngine
from kyojin_core.server.mlx_engine import MlxEngine
from tests.server.test_mlx_engine import FakeStepper, _core_device  # noqa: F401


CAP = 10_000


def _budget(eng, cap=CAP):
    eng.kv_per_token_bytes = 1024.0
    eng.kv_room_bytes = (512 << 20) + cap * 1024 if cap else 0      # 0 = unmeasured: no cap
    return eng


def _eng():
    return _budget(MlxEngine(lambda: FakeStepper(), ctx=128, log=lambda *a: None))


def _wave(*lens):
    return NS(lanes=NS(values=lambda: [NS(s=NS(ids=[0] * n), fed=[]) for n in lens]))


def test_first_large_request_always_admitted():
    assert _eng()._admit_allow(NS(ids=[0] * 50_000))


def test_second_request_queues_over_cap():
    eng = _eng()
    eng._wave = _wave(6000)
    assert eng.live_kv_tokens() == 6000
    assert not eng._admit_allow(NS(ids=[0] * 5000))
    assert eng._admit_allow(NS(ids=[0] * 4000))
    assert eng.status()["max_live_kv_tokens"] == CAP


def test_admits_after_lane_finishes_or_cap_off():
    eng = _eng()
    eng._wave = _wave(6000)
    s = NS(ids=[0] * 5000)
    assert not eng._admit_allow(s)
    eng._wave = None
    assert eng._admit_allow(s)
    eng._wave = _wave(6000)
    _budget(eng, 0)
    assert eng._admit_allow(s)


def test_batch_engine_applies_the_same_cap():
    eng = _budget(BatchGraphEngine.__new__(BatchGraphEngine))
    eng.act = LaneSet(cap=4)
    eng.nslots, eng.stats = 1, {}                                     # one slot: the VRAM ladder admits, only the shared cap decides
    eng.act[0] = NS(s=NS(ids=[0] * 6000, rope=None), nxt=1, coal_marked=False)
    req = lambda n: NS(ids=[0] * n, rope=None, handle=NS(cancelled=NS(is_set=lambda: False)))
    assert not eng._admit_allow(req(5000))
    assert eng._admit_allow(req(4000))
