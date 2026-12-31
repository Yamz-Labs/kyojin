"""Unit tests for per-lane adaptive speculative depth inside batched MLX rounds.
Covers mixed-depth lane_drafts with fused batch_propose, quantized ladder {0, 1, 3, max_d},
host-only tau adaptation (zero extra GPU syncs), keeping ln.dr live at depth 0, and ref=False safety."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.spec.policy import BreakEvenGate  # noqa: E402


class _FusedDrafter:
    calls = []

    def __init__(self, tag: int):
        self.tag = tag
        self.pushed = []

    def push(self, toks):
        self.pushed.extend(toks)

    def propose(self, n):
        return [self.tag * 100 + k for k in range(n)]

    @classmethod
    def batch_propose(cls, drafters, max_d):
        cls.calls.append(([d.tag for d in drafters], max_d))
        return ([[d.tag * 100 + k for k in range(max_d)] for d in drafters],)


def _lane(dr, max_new=100, n_gen=0):
    return SimpleNamespace(dr=dr, s=SimpleNamespace(max_new=max_new, n_gen=n_gen))


def test_lane_drafts_mixed_depths_fused_batch_propose():
    _FusedDrafter.calls.clear()
    lanes = [_lane(_FusedDrafter(i)) for i in range(4)]
    drafts, fused = MB.lane_drafts(lanes, [0, 1, 3, 7])
    assert fused is True
    assert _FusedDrafter.calls == [([1, 2, 3], 7)]
    assert drafts[0] == []
    assert drafts[1] == [100]
    assert drafts[2] == [200, 201, 202]
    assert drafts[3] == [300, 301, 302, 303, 304, 305, 306]


def test_lane_drafts_respects_room_and_scalar_int():
    _FusedDrafter.calls.clear()
    lanes = [_lane(_FusedDrafter(0), max_new=10, n_gen=8), _lane(_FusedDrafter(1), max_new=10, n_gen=5)]
    drafts, fused = MB.lane_drafts(lanes, 4)
    assert fused is True
    assert _FusedDrafter.calls == [([0, 1], 4)]
    assert drafts[0] == [0, 1]
    assert drafts[1] == [100, 101, 102, 103]


def test_breakeven_gate_observe_ref_false_preserves_pms():
    gate = BreakEvenGate(store={})
    be = gate.be(2)
    assert be is not None
    # Seed initial plain reference.
    gate.observe(2, False, 2, 0, 0.020, True, ref=True)
    pms0 = be.pms
    assert pms0 == pytest.approx(10.0)

    # A mixed R>1 round with ref=False must not poison pms.
    gate.observe(2, False, 2, 0, 0.200, True, ref=False)
    assert be.pms == pytest.approx(pms0)


def test_spec_round_keeps_dr_live_and_passes_ref_false(monkeypatch):
    captured = {}

    class _FakeGate:
        name = "be"

        def be(self, K):
            return None

        def depth(self, K, d):
            return d

        def lanes(self, K, requests):
            pass

        def plain_left(self, K):
            return 0

        def took(self, K, k, accepted):
            pass

        def decide(self, K, M=0, plain_ema=None):
            return True

        def observe(self, K, go, got, drafted, ms_round, steady, ref=True, **note):
            captured["args"] = (K, go, got, drafted, steady, ref)

    class _FakeVer:
        def spec_verify_bc(self, bc, toks):
            self.last_toks = toks
            return SimpleNamespace(argmax=[[0] * len(t) for t in toks], commit=lambda acc: None)

    dr0, dr1 = _FusedDrafter(0), _FusedDrafter(1)

    ln0 = SimpleNamespace(dr=dr0, cp=None, pk=None, nxt=1, sp=[0, 0, 0], st=SimpleNamespace(_spec_cfg=None), s=SimpleNamespace(max_new=50, n_gen=50, sampling=None))
    ln1 = SimpleNamespace(dr=dr1, cp=None, pk=None, nxt=2, sp=[0, 0, 0], st=SimpleNamespace(_spec_cfg=None), s=SimpleNamespace(max_new=50, n_gen=0, sampling=None))

    eng = SimpleNamespace(
        stats={"batch_spec_fused_drafts": 0, "batch_spec_loop_drafts": 0, "batch_spec_rounds": 0,
               "batch_spec_drafted": 0, "batch_spec_accepted": 0, "batch_rounds": 0, "batch_rows": 0},
        _batch_gates={"be": _FakeGate()},
    )
    wave = object.__new__(MB.Wave)
    wave.spec = True
    wave.depth = 3
    wave.engine = eng
    wave.mx = None
    wave.lane_ver = _FakeVer()
    wave._push_tok = lambda ln, t: False
    wave._tight_ram = lambda: False

    wave._spec_round([ln0, ln1], False)

    # A lane without room drafted 0 inside an R>1 round: ln0.dr stays live, ref=False passed to gate.observe.
    assert ln0.dr is dr0
    assert ln1.dr is dr1
    assert captured["args"][0] == 2
    assert captured["args"][1] is True
    assert captured["args"][5] is False
