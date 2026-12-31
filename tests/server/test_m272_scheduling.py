# SPDX-License-Identifier: MIT
"""m272 scheduling rules, no device: one live bucket per batched verify, bounded programs, which prefills a mixed step packs, the compile speed
verdict, the marks' byte bound, the cache that stays and the working-set reading."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.backends import mlx_memory
from kyojin_core.engine import decode_plan
from kyojin_core.engine.graph_decode_ops import CompiledRounds, Programs
from kyojin_core.server import mlx_batch as MB


def _bucket(n):
    b = 256
    while b < n:
        b += b // 4
    return b


class Lane:
    def __init__(self, n):
        self.n, self.ex = n, NS(state={})

    def _set_live(self, n, lmin=None, mincap=0, rows=None):
        return _bucket(max(n, lmin or 0))


@pytest.mark.parametrize("n", [2, 4, 8, 16])
def test_batched_verify_has_one_bucket_key(n):
    R = CompiledRounds.__new__(CompiledRounds)
    R._mincap = lambda lanes, m: 0
    keys, per_lane = set(), set()
    for round_ in range(200):                                  # lanes of very unequal lengths that grow round after round
        for one, seen in ((True, keys), (False, per_lane)):
            lanes = [Lane(700 + i * 900 + round_ * 7) for i in range(n)]
            _, _, lbs = R._take_rows(lanes, [[1, 2, 3, 4]] * n, one=one)
            if one:
                assert len(set(lbs)) == 1
            seen.add(lbs)
    assert len(keys) < len(per_lane) and len(keys) <= 16


def test_programs_evict_the_least_recently_used():
    live = {}
    p = Programs(live, {}, set())
    call = lambda k: p.call(k, run=lambda e: e, build=lambda: (k, k), eager=lambda warm: None, keep_max=2)
    call("a"), call("b"), call("a"), call("c")
    assert list(live) == ["a", "c"]

