"""A plain price lent by a narrower width (no plain round of its own yet) is good for a win, never for a loss."""
import pytest

from kyojin_core.spec.policy import AdaptGate


def _won(gate, n):
    gate._rec(n).update(win=True, probed=True)


def _gate():
    g = AdaptGate(clock=lambda: 0.0)
    g.ran(8, 0.14), g.ran(8, 0.14), g.ran(8, 0.14)
    _won(g, 8)
    g.drafting = True
    return g


@pytest.mark.parametrize("spec_s, verdict", [(0.20, None), (0.10, True)])
def test_a_lent_price_gives_a_win_but_no_loss(spec_s, verdict):
    g = _gate()
    assert not g.skip(9) and g.ad[9]["lent"]                   # 0.14 s lent by 8 lanes
    for _ in range(40):
        if g.ad[9].get("probed") or g.trial != 9:
            break
        g.observe(9, True, 9, 27, spec_s, True)                # one token a lane: pays only well under the plain price
    assert g.ad[9]["win"] is verdict
    if verdict is None:                                        # measured: the same rounds now pay against its own plain ones
        assert g.ad[9]["t_plain"] is None and g.keeps(9)
        g.drafting = True                                      # drafts pay elsewhere: still nothing lent to this width again
        assert g.skip(9) and g.ad[9]["t_plain"] is None
        for _ in range(3):
            g.ran(9, 0.25, followed=True, ahead=False)
        assert not g.skip(9) and g.trial == 9
        for _ in range(40):
            if g.ad[9].get("probed"):
                break
            g.observe(9, True, 9, 27, spec_s, True)
        assert g.ad[9]["win"] is True
