# SPDX-License-Identifier: MIT
"""A decode round is priced from the end of the one before: the admission between them (a queued request refused again each step) is no part of it."""
import pytest

from kyojin_core.server.engine import Engine


def test_admission_time_is_left_out_of_the_next_round():
    now = [10.0]
    e = Engine.__new__(Engine)
    e._clock_now = lambda: now[0]
    e._may_admit, e._tick = lambda: True, lambda: None
    e._admit = lambda: now.__setitem__(0, now[0] + 0.009)
    e._round_end = ([1], 9.999)
    e._step()
    assert e._round_end[0] == [1] and abs(e._round_end[1] - 10.008) < 1e-9


def test_a_step_in_flight_ran_beside_the_admission():
    """step 13 ms, admission 9 ms while the step launched ahead runs on the device: the round took 13 ms, not 4"""
    now = [10.0]
    e = Engine.__new__(Engine)
    e._clock_now = lambda: now[0]
    e._may_admit, e._tick = lambda: True, lambda: None
    e._admit = lambda: now.__setitem__(0, now[0] + 0.009)
    e._round_end, e._flying = ([1], 10.0), ([1], None, None)
    e._step()
    assert 10.013 - e._round_end[1] == pytest.approx(0.013)
