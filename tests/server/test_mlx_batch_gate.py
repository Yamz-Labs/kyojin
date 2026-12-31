"""K-lane break-even of the MLX batch spec rounds (mlx_batch.lane_gate: spec.policy.BreakEven per lane count K, aggregate rates). A fake
clock charges every batch_verify by its rows: when the R = 1 + depth row verify of K lanes costs more than its accepted drafts bring, the
lanes run the plain decode of a server without speculation (batch_step, no verify pass, no taps) and replay the rows they missed before a probe
(the oracle drafter asserts its head never falls behind); when drafting wins it keeps drafting. Same text in every case. No model, no GPU."""
import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from tests.server.test_mlx_batch_4u import USERS, fake_batch_step, four_users, ref  # noqa: E402
from tests.server.test_mlx_batch_spec import fake_batch_verify, specs  # noqa: E402,F401

T = [0.0]
STEPS, ROWS = [], []


@pytest.fixture
def clocked(specs, monkeypatch):  # noqa: F811
    """specs + a clock that only the device calls move: verify = base + per_row x the drafts of all lanes ms, plain step = base ms"""
    T[0] = 0.0
    STEPS.clear()
    ROWS.clear()
    monkeypatch.setattr(MB, "_clock", lambda: T[0])
    for k in [k for k in list(__import__("os").environ) if k.startswith("KYOJIN_SPEC_BE_") or k == "KYOJIN_SPEC_GATE"]:
        monkeypatch.delenv(k)

    def build(per_row, base=10.0):
        def verify(lanes, rows, prof=None):
            ROWS.append(max(map(len, rows)))
            T[0] += (base + per_row * (sum(map(len, rows)) - len(lanes))) / 1e3
            return fake_batch_verify(lanes, rows, prof)

        def step(lanes, toks, prof=None):
            STEPS.append(len(lanes))
            T[0] += base / 1e3
            return fake_batch_step(lanes, toks, prof)
        monkeypatch.setattr(BD, "batch_verify", verify)
        monkeypatch.setattr(BD, "batch_step", step)
        return specs()
    return build


def _same_text(res, n):
    for k, (toks, reason, _) in enumerate(res):
        assert reason == "length" and toks == ref(USERS[k], n), k


def test_losing_verify_runs_the_plain_decode_same_text(clocked):
    eng, st = clocked(per_row=20.0)                    # 4 lanes x 3 drafts: 250 ms for ~9 tokens vs 10 ms for 4 plain
    res = four_users(eng, st, n_new=200)
    _same_text(res, 200)
    S, be = eng.stats, eng._batch_be
    assert S["batch_spec_gate_plain"] == S["batch_step_rounds"] == len(STEPS) > 100   # every plain round of the gate is the server's own plain step
    assert all(r > 1 for r in ROWS)                     # and none is a one-row verify pass
    assert be[4].state == "off" and not any(g.n["be_probes"] for g in be.values())   # so clear a loss is not probed again within these tokens
    assert S["batch_spec_drafted"] < 0.25 * 4 * 199
    assert S["batch_spec_resynced"] == S["batch_spec_dropped"] == S["batch_spec_no_taps"] == 0


def test_a_probe_replays_the_missed_rows_same_text(clocked, monkeypatch):
    from kyojin_core.spec.breakeven import BreakEven
    monkeypatch.setattr(BreakEven, "cost_cool", lambda self: 0)
    eng, st = clocked(per_row=20.0)
    _same_text(four_users(eng, st, n_new=200), 200)
    S = eng.stats
    assert eng._batch_be[4].n["be_probes"] > 0 and S["batch_spec_resynced"] > 0 and S["batch_spec_dropped"] == S["batch_spec_no_taps"] == 0


def test_winning_verify_keeps_drafting(clocked):
    eng, st = clocked(per_row=0.5)                     # 16 ms for ~9 tokens vs 10 ms for 4: spec wins
    res = four_users(eng, st, n_new=120)
    _same_text(res, 120)
    S, be = eng.stats, eng._batch_be
    assert not any(g.n["be_off"] for g in be.values()), {k: g.n for k, g in be.items()}
    assert len(STEPS) == S["batch_spec_gate_plain"]
    assert S.get("batch_spec_gate_plain", 0) < 0.2 * S["batch_spec_rounds"]   # only the plain re-measures
    assert S["batch_spec_accepted"] > 4 * 119 / 3


def test_drafting_time_is_part_of_the_price(clocked, monkeypatch):
    """the verify pass alone would pay (16 ms for ~9 tokens against 10 ms for 4), with 30 ms of drafting before it the round loses"""
    from kyojin_core.spec import lane_rounds
    eng, st = clocked(per_row=0.5)
    draft = lane_rounds.lane_drafts

    def slow(dec, depths, *length):
        T[0] += 0.030
        return draft(dec, depths, *length)
    monkeypatch.setattr(lane_rounds, "lane_drafts", slow)
    res = four_users(eng, st, n_new=200)
    _same_text(res, 200)
    assert eng._batch_be[4].n["be_off"] > 0 and len(STEPS) > 50, dict(eng.stats)


def test_gate_off_switch_always_drafts(clocked, monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    eng, st = clocked(per_row=20.0)
    res = four_users(eng, st, n_new=40)
    _same_text(res, 40)
    assert not getattr(eng, "_batch_be", None) and eng.stats.get("batch_spec_gate_plain", 0) == 0 and not STEPS


def test_warm_batch_covers_every_lane_count_verify(specs, monkeypatch):  # noqa: F811
    """the first K-lane verify of a server compiles its shapes (DS4.1 K=2 x 4 rows: 2.4 s on the first users' TTFT): warm_batch runs one per
    K = 2 .. slots and draft row count, on the pooled lanes, and the wave after it still writes the reference text"""
    eng, st = specs()
    seen = []

    def rec(lanes, rows, prof=None):
        seen.append((len(lanes), len(rows[0])))
        return fake_batch_verify(lanes, rows, prof)
    monkeypatch.setattr(BD, "batch_verify", rec)
    eng.warm_ids, ctx, eng.ctx = [5, 6, 7], eng.ctx, 128          # ctx 128: no long first piece (the fake lane reads <= 64-row chunks)
    eng.warm_batch()
    assert set(seen) == {(4, 4)}                                  # before the port opens: the full wave's verify of a full draft
    while eng.idle_warm.jobs:
        eng.idle_warm.step()
    eng.ctx = ctx
    assert set(seen) == {(k, r) for k in range(2, 5) for r in range(2, 5)}, seen
    assert len(eng._lane_pool) == 4
    _same_text(four_users(eng, st, n_new=40), 40)


def test_warm_batch_caps_at_8_lanes_when_slots_large(specs, monkeypatch):  # noqa: F811
    """--slots 64/100 must not run O(slots^2) warm_batch verify passes at startup; lanes above 8 are created on demand"""
    eng, _ = specs()
    eng.batch_slots = 64
    seen = []

    def rec(lanes, rows, prof=None):
        seen.append((len(lanes), len(rows[0])))
        return fake_batch_verify(lanes, rows, prof)
    monkeypatch.setattr(BD, "batch_verify", rec)
    eng.warm_ids, ctx, eng.ctx = [5, 6, 7], eng.ctx, 128
    eng.warm_batch()
    eng.ctx = ctx
    assert max(k for k, _ in seen) == 8
    assert len(eng._lane_pool) == 8
