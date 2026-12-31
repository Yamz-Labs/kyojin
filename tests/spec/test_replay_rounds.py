"""The draft length on recorded rounds of a served model: near what the known pass prices allow, whatever the warm-up read for them."""
import json
import os

import pytest

from kyojin_core.spec.breakeven import BreakEvenPrior
from kyojin_core.spec.policy import CostModel
from tests.spec.replay_rounds import known_prices, serve, serve_all, speed

D = json.load(open(os.path.join(os.path.dirname(__file__), "..", "data", "block_head_rounds.json")))
VERIFY, WARM_UP = ({int(r): ms for r, ms in D[k].items()} for k in ("verify", "warm_up"))
KW = dict(verify=VERIFY, plain=D["plain"], depth=5)


@pytest.mark.parametrize("pipe", [True, False])
@pytest.mark.parametrize("seed", [VERIFY, WARM_UP], ids=["true_prices", "warm_up_prices"])
# a chain pays a draft before it reads its confidence, the reference does not: a lower bar (SpecGain off-gate keeps drafting through brief ~0.98 dips, nudging true_prices-False 0.971 -> 0.970)
@pytest.mark.parametrize("opens,draft,near", [(5, (D["draft"], 0.0), 0.965), (1, (D["draft"], 0.0), 0.94), (1, (0.6, 1.15), 0.92)], ids=["block", "block_read_one_by_one", "chain"])
def test_near_the_known_prices(opens, draft, near, seed, pipe):
    got = serve_all(D["answers"], seed, opens=opens, draft=draft, pipe=pipe, **KW)
    best = speed([known_prices(a, VERIFY, draft) for a in D["answers"]])
    assert speed(got) >= near * best, (speed(got), best)
    assert all(tokens / ms >= 1 / D["plain"] for ms, tokens, *_ in got)       # no answer under plain decode


def test_a_width_no_round_ran_costs_at_most_one_more_step_of_the_last_measured_one():
    c = CostModel()
    c.seed({r: ms / 1e3 for r, ms in WARM_UP.items()})
    assert c.verify(4) == pytest.approx(min(WARM_UP[r] for r in WARM_UP if r >= 4))   # nothing measured: warm-up price, monotonically clamped to wider seeded rows (50.1 -> 49.3)
    c.obs_verify(1, 18.8)
    c.obs_verify(2, 25.9)
    assert c.verify(3) == pytest.approx(33.0) and c.verify(4) == pytest.approx(40.1)
    c.obs_verify(3, 31.1)
    assert c.verify(3) == pytest.approx(31.1) and c.verify(4) == pytest.approx(36.3)


def test_narrow_prices_read_high_do_not_hold_a_block_head_at_the_wide_draft():
    """a served table after slow first passes: 1 to 3 rows above the 4-row price, so the envelope gave them all that price, 3 drafts won every round
    (293 of 329) and the narrow rows were never read again"""
    cost, prior = CostModel(), BreakEvenPrior()
    cost.v = {r: k * VERIFY[4] for r, k in {1: 1.07, 2: 1.13, 3: 1.46, 4: 1.0, 6: 1.34}.items()}
    got = [serve(a, cost, prior, sig=i, opens=5, draft=(D["draft"], 0.0), **KW) for i, a in enumerate(D["answers"])]
    best = speed([known_prices(a, VERIFY, (D["draft"], 0.0)) for a in D["answers"]])
    assert speed(got) >= 0.96 * best, (speed(got), best)
    assert sum(g[3] for g in got) < 2.8 * sum(g[2] for g in got)               # drafts per round: 2.5 from true prices, 3.4 when held


def test_a_width_priced_above_a_wider_measured_one_is_measured_again():
    c = CostModel()
    for rows, ms in ((2, 60.0), (2, 60.0), (4, 46.0), (4, 46.0), (6, 57.0), (6, 57.0)):
        c.obs_verify(rows, ms)
    assert c.verify(2) == pytest.approx(min(c.v[2], c.v[4]))                     # just measured: the envelope only
    for _ in range(c.STALE):
        c.obs_verify(4, c.v[4])
    a, b = c.v[4], c.v[6]
    assert c.verify(2) == pytest.approx(max(a - (b - a), a / 2))                 # the line of the wider passes, so that the next choice can try it
    c.obs_verify(2, 30.0)
    assert c.v[2] == 30.0 and c.verify(2) == 30.0                              # that pass replaces the old price
