# SPDX-License-Identifier: MIT
"""A copy goes on past one replaced token (SpecController._resume_past, a renamed name in a repeated text): after NG_SKIP_RUN kept tokens
only, one round only, never where the text did not replace a token. CPU, no model."""
from kyojin_core.spec import policy as P

TEXT = list(range(100, 140))


def copied(run, accepted, drafted=7, bonus=999):
    """a controller after a copy of `drafted` tokens from TEXT[3] that kept `accepted`, `run` tokens already kept before it"""
    ctl = P.SpecController()
    ctl.reset(TEXT)
    ctl.push(TEXT[3:3 + accepted] + [bonus])
    ctl._copy_src, ctl._run = 3, run
    ctl._resume_past(accepted, drafted, True)
    return ctl


def test_a_copy_goes_on_after_the_replaced_token():
    ctl = copied(run=P.NG_SKIP_RUN, accepted=2)
    skip = 3 + 2 + 1
    assert ctl._skip == skip
    assert ctl._copy_lookup(5)[0] == TEXT[skip:skip + 5]


def test_a_short_run_is_no_replacement():
    assert copied(run=0, accepted=P.NG_SKIP_RUN - 1)._skip == -1


def test_a_whole_copy_adds_to_the_run():
    ctl = copied(run=2, accepted=7)
    assert ctl._skip == -1 and ctl._run == 9


def test_a_head_round_ends_the_resume():
    ctl = copied(run=P.NG_SKIP_RUN, accepted=2)
    ctl._resume_past(3, 3, False)
    assert ctl._skip == -1 and ctl._run == 0
