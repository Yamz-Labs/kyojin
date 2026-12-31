"""SpecController.stats() carries raw per-position reached / accepted counts (the accept rate of draft position j = accepted[j] / reached[j])"""
from kyojin_core.spec import policy as P


def test_pos_counts_follow_the_accept_rule():
    c = P.SpecController(head_depth=3, cost=P.CostModel())
    for mode, drafted, accepted in (("head", 4, 2), ("head", 3, 3), ("ng", 5, 0)):
        c.mode = mode
        c.observe(accepted, accepted + 1, 10.0, drafted, captured=True)
    s = c.stats()
    assert s["pos_reached"]["head"][:5] == [2, 2, 2, 0, 0]        # both rounds reach positions 0..2 (accepted + the first reject)
    assert s["pos_accepted"]["head"][:5] == [2, 2, 1, 0, 0]
    assert s["pos_reached"]["ng"][:2] == [1, 0] and s["pos_accepted"]["ng"][:2] == [0, 0]
