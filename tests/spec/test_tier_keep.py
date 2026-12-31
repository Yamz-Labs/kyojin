"""V1 v1.8.9's keep test (reach >= 0.3) as the cap of the measured controller's kept head depth."""
from kyojin_core.spec.policy import tier_keep


def test_first_draft_always_kept():
    assert tier_keep([0.05], 7) == (1, True)


def test_keep_while_reach_holds():
    assert tier_keep([0.9, 0.5], 7) == (2, True)                    # reach 0.45 >= 0.3
    assert tier_keep([0.9, 0.2, 0.99], 7) == (1, False)             # reach 0.18 < 0.3: draft 2 and the rest dropped
    assert tier_keep([0.99] * 6 + [0.9], 7) == (7, False)           # high reach: deep drafts stay (the controller prices them)


def test_maxd_caps():
    assert tier_keep([1.0] * 9, 7) == (7, False)
