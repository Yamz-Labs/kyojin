"""Warm-up seeds of the spec cost table are a prior, not measurements (spec/policy.py CostModel).

Measured on GLM-5.3-Flash (box, gfx1151, depth-2 MTP head): the warm-up seeded verify_ms {1: 117, 2: 143, 3: 166, 4: 174, ...} while real rounds
cost {1: 62, 2: 69, 4: 97}; the 3-row pass (the head's own depth) was never picked, so it kept a seed-derived 115 ms (> the measured 4-row 97 ms)
and the controller drafted 1 instead of 2 (hist_d {1: 106, 3: 15}). Same synthetic world as test_spec_controller.py (virtual clock, known
acceptance), with those seeds and costs: the controller must land on the best fixed depth."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.policy import CostModel  # noqa: E402
from tests.spec.test_spec_controller import best_fixed, build, plain, run  # noqa: E402

REAL = {1: 62.0, 2: 69.0, 3: 76.0, 4: 97.0, 5: 132.0, 6: 148.0, 7: 156.0, 8: 168.0}
SEED = {1: 117.0, 2: 143.0, 3: 166.0, 4: 174.0, 5: 183.0, 6: 199.0, 7: 207.0, 8: 219.0}
ACC = lambda j, n: (0.75, 0.65)[j] if j < 2 else 0.3            # noqa: E731


class TableCost:
    fill, step = 7.8, 3.4

    def verify(self, rows):
        return REAL[min(rows, 8)]


def _glm_like(monkeypatch):
    gs, clock, cost = build(monkeypatch, ACC, cost=TableCost(), depth=2)
    gs.cost.seed({r: v * 1e-3 for r, v in SEED.items()})
    ids = [5, 9, 1]
    out, n, ms = run(gs, clock, ids, 1200)
    assert out == plain(ids, 1200)                                     # exact whatever it drafts
    hd = gs.pol_last.hist_d[len(gs.pol_last.hist_d) // 2:]
    return n / ms, max(set(hd), key=hd.count), gs


def test_inflated_seeds_do_not_hide_the_best_depth(monkeypatch):
    bd, rates = best_fixed(ACC, TableCost(), 7, 2)
    assert bd == 2
    got, mode, gs = _glm_like(monkeypatch)
    assert mode == bd and got >= 0.95 * rates[bd], (got, mode, rates, gs.pol_last.stats())


def test_cost_model_seed_rules():
    c = CostModel()
    c.seed({1: 0.1, 2: 0.2, 4: 0.4})
    assert c.verify(3) == pytest.approx(300.0)                         # seeds interpolate like measurements
    c.obs_verify(2, 100.0)                                             # first real observation of a seeded row: replaces it, the seeds follow x 0.5
    assert c.v == pytest.approx({1: 50.0, 2: 100.0, 4: 200.0})
    c.obs_verify(2, 120.0)                                             # then the usual EMA
    assert c.v[2] == pytest.approx(105.0)
    c.obs_verify(4, 90.0)                                              # a measured bigger pass is the ceiling of the smaller ones (monotone)
    assert c.verify(3) <= c.verify(4) == pytest.approx(90.0) and c.verify(2) <= 90.0
    c2 = CostModel()
    c2.obs_verify(1, 10.0)                                             # no seed: the first pass of a shape is provisional (a cold pass),
    c2.obs_verify(1, 20.0)                                             # the second replaces it (bounded 3x), then the usual EMA
    assert c2.v[1] == pytest.approx(20.0)
    c2.obs_verify(1, 10.0)
    assert c2.v[1] == pytest.approx(17.5)


def test_a_one_off_first_pass_does_not_reprice_the_seeds():
    c = CostModel()
    c.seed({1: 0.1, 2: 0.2, 4: 0.4})
    c.obs_verify(4, 40000.0)                                           # 100 x the seed (a kernel built at its first use): believed by nobody yet
    assert c.v == pytest.approx({1: 100.0, 2: 200.0, 4: 400.0})
    c.obs_verify(4, 420.0)                                             # the next pass prices the row, and the seeds follow it
    assert c.v == pytest.approx({1: 105.0, 2: 210.0, 4: 420.0})
    c = CostModel()
    c.seed({1: 0.1, 2: 0.2, 4: 0.4})
    c.obs_verify(4, 800.0)                                             # really twice as slow: the second pass says so again
    c.obs_verify(4, 800.0)
    assert c.v == pytest.approx({1: 200.0, 2: 400.0, 4: 800.0})
