"""KYOJIN_SPEC_POLICY_FROZEN: the controller's cost table is calibrated at warm-up, frozen and quantized; while serving no wall-clock time enters its
state, so its draft choices (hence the verify row counts, hence greedy text on a real GPU) depend on (prompt, config, frozen table) only.
CPU, with the synthetic world of test_spec_controller (virtual clock, known acceptance)."""
import json
import random

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import policy as pol  # noqa: E402
from kyojin_core.spec.policy import CostModel  # noqa: E402
from tests.spec.test_spec_controller import Cost, build, plain  # noqa: E402


class Noisy(Cost):
    """the same costs times a random factor per call once `noise` is set (timing jitter while serving)"""
    def __init__(self, noise=0.0, seed=0, **kw):
        super().__init__(**kw)
        self.noise, self.r = noise, random.Random(seed)
        self._fill, self._step = self.fill, self.step

    def _j(self):
        return 1.0 + self.noise * (2.0 * self.r.random() - 1.0)

    def verify(self, rows):
        return super().verify(rows) * self._j()

    def __getattribute__(self, k):
        if k in ("fill", "step") and object.__getattribute__(self, "noise"):
            return object.__getattribute__(self, "_" + k) * object.__getattribute__(self, "_j")()
        return object.__getattribute__(self, k)


ACC = lambda j, n: 0.9 if j < 2 else 0.55        # a mid case: the best depth sits between choices, so timing noise moves the adaptive choice


def serve(monkeypatch, frozen, noise_seed, tmp_path=None, path=None):
    pol._SHARED.clear()
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", path or ("1" if frozen else "0"))
    cost = Noisy()
    gs, clock, _ = build(monkeypatch, ACC, cost=cost, seed=3)
    t = gs.freeze_cost([1, 2, 3, 4] * 8, 64)                                # calibration: noise-free here
    gs.dr.r = random.Random(42)                                               # the synthetic head's acceptance draws restart (a reload skips the calibration's draws)
    cost.noise, cost.r = 0.3, random.Random(noise_seed)                       # serving: +-30 % jitter on every timed call
    hist = []
    for k in range(3):
        ids = [5 + k, 9, 11] * 20
        out = gs.generate(ids, 160)
        assert out == plain(ids, len(out))                                    # greedy exactness whatever the controller drafts
        hist.append(list(gs.pol_last.hist_d))
    return t, hist, gs


def test_frozen_choices_ignore_serving_time(monkeypatch):
    t1, h1, gs = serve(monkeypatch, True, noise_seed=1)
    t2, h2, _ = serve(monkeypatch, True, noise_seed=2)
    assert t1 is not None and t1["frozen"] and t1 == t2
    assert h1 == h2                                                           # the same draft counts round by round, whatever the clock says
    assert gs.pol_last.stats()["cost_frozen"] is True
    assert gs.cost.to_dict() == t1                                            # serving never moved the table


def test_adaptive_mode_is_untouched(monkeypatch):
    t, h, gs = serve(monkeypatch, False, noise_seed=1)
    assert t is None and not gs.cost.frozen


def test_saved_table_is_reloaded(monkeypatch, tmp_path):
    p = str(tmp_path / "cost.json")
    t1, h1, _ = serve(monkeypatch, True, noise_seed=1, path=p)
    assert json.load(open(p)) == t1
    t2, h2, _ = serve(monkeypatch, True, noise_seed=5, path=p)               # second "restart": loads the file, no calibration
    assert t2 == t1 and h2 == h1


def test_shipped_table_needs_no_calibration(monkeypatch, tmp_path):
    t1, h1, gs = serve(monkeypatch, True, noise_seed=1)
    p = tmp_path / "shipped.json"; p.write_text(json.dumps(t1))
    pol._SHARED.clear()
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", str(p))
    gs2, clock, _ = build(monkeypatch, ACC, cost=Noisy(), seed=3)
    called = []
    monkeypatch.setattr(gs2, "generate", lambda *a, **k: called.append(1))
    assert gs2.freeze_cost([1, 2, 3, 4] * 8, 64) == t1 and not called and gs2.spec_cost_source == str(p)
    short = dict(t1, verify={k: v for k, v in t1["verify"].items() if k != "8"})      # does not cover the armed verify rows: calibrate instead
    p.write_text(json.dumps(short)); pol._SHARED.clear()
    gs3, _, _ = build(monkeypatch, ACC, cost=Noisy(), seed=3)
    assert gs3.freeze_cost([1, 2, 3, 4] * 8, 64)["frozen"] and gs3.spec_cost_source == "warm-up calibration"


def test_freeze_quantizes_to_plain_step_units():
    c = CostModel()
    c.v = {1: 20.0, 2: 25.3, 4: 26.9}; c.fill, c.step = 4.1, 1.49
    t = c.freeze()
    assert c.v[1] == 1.0 and abs(c.v[2] - 1.26) < 1e-9 and abs(c.v[4] - 1.34) < 1e-9
    assert abs(c.fill - 0.2) < 1e-9 and abs(c.step - 0.08) < 1e-9 and t["frozen"]
    c.obs_verify(2, 99.0); c.obs_fill(9.0); c.obs_step(9.0); c.seed({3: 1.0})
    assert c.v == {1: 1.0, 2: c.v[2], 4: c.v[4]} and 3 not in c.v and abs(c.fill - 0.2) < 1e-9
    d = CostModel(); d.load(t)
    assert d.frozen and d.v == c.v and d.fill == c.fill and d.step == c.step


def test_freeze_and_load_drop_warmup_seeds():
    """RC seed handling (seeded / s0 / ratios) must not survive a freeze or a load: a frozen table is all fact, so verify()'s monotone envelope
    sees every row, and a later observation cannot rescale seed-only rows."""
    c = CostModel()
    c.seed({1: 0.010, 2: 0.012, 3: 0.016})
    assert c.seeded == {1, 2, 3}
    c.obs_verify(1, 10.0)                          # first real measure of row 1 (seed fix path, if enabled)
    t = c.freeze()
    assert c.frozen and c.seeded == set() and c.s0 == {} and c.ratios == []
    v2 = c.verify(2)
    c.obs_verify(2, 99.0)
    assert c.verify(2) == v2                         # frozen: no observation moves it
    d = CostModel(); d.seed({1: 0.5, 2: 0.5})
    d.load(t)
    assert d.frozen and d.seeded == set() and d.v == c.v
    assert d.verify(2) == c.verify(2)


@pytest.mark.parametrize("head", [True, False])
def test_one_calibration_prices_every_width(monkeypatch, head):
    """GraphSpec and the stepper engine freeze through one body (stepper_spec.SpecPolicy): the timed widths replace what the rounds measured, a
    draft no controller timed takes the timed one"""
    from kyojin_core.server.mlx_engine import MlxEngine
    from kyojin_core.spec.graph_spec import GraphSpec
    assert GraphSpec.freeze_cost is MlxEngine.freeze_cost and GraphSpec._price_table is MlxEngine._price_table
    pol._SHARED.clear()
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", "1")
    gs, _, _ = build(monkeypatch, ACC, cost=Cost(), seed=3)
    n = gs.spec_depth + 1
    monkeypatch.setattr(gs, "_time_spec_widths", lambda: {T: (0.010 + 0.002 * (T - 1), 0.0 if head else 0.001 * (T - 1)) for T in range(1, n + 1)})

    def rounds(ids, n_new):
        gs.cost.obs_verify(1, 80.0)                                      # a cold round
        gs.cost.fill, gs.cost.step = (3.0, 1.0) if head else (None, None)
        return ()
    monkeypatch.setattr(gs, "_calibration_rounds", rounds)
    t = gs.freeze_cost([1, 2, 3, 4], 8)
    assert t["verify"] == {str(T): round(1.0 + 0.2 * (T - 1), 6) for T in range(1, n + 1)}
    assert (t["fill"], t["step"]) == ((0.3, 0.1) if head else (0.1, 0.1))
