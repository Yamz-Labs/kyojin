# SPDX-License-Identifier: MIT
from kyojin_core.engine import sched


def test_shared_point_floors_the_common_prefix_and_keeps_a_last_token():
    a, b = list(range(100)), list(range(70)) + [-1] * 30
    assert sched.shared_point(a, b) == 70 and sched.shared_point(a, b, 16) == 64
    assert sched.shared_point(a, list(a)) == 99                       # the same prompt: each keeps its last token to read
    assert sched.shared_point(a, a[:40], 16) == 32 and sched.shared_point([0], a) == 0
    assert sched.shared_point(a, b, 0) == 70                          # grain floor 1
