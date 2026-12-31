# SPDX-License-Identifier: MIT
"""PrefixCache head reserve: a short shared head snapshot survives many large long-context snapshots."""
import math

import pytest

from kyojin_core.engine.prefix_cache import PrefixCache, prefix_digests


class _Sized:
    """a cache is its token count; one byte per token"""
    def snapshot(self, c): return c
    def restore(self, s): return s
    def nbytes(self, s): return s
    def shared_parts(self, s): return {}


HEAD = list(range(1809))


def _key(ids):
    return prefix_digests(ids, [len(ids)])[0]


def _run(pc, agents=40, n=212_000):
    pc.store(_key(HEAD), len(HEAD))
    assert pc.lookup(HEAD + [-1])[0] == len(HEAD)          # a second session restores it
    for a in range(agents):
        ids = HEAD + [10_000 + a] * (n - len(HEAD))
        pc.store(_key(ids), n)
    return pc.lookup(HEAD + [-2])[0]                        # post-compaction prompt: head + a new summary


@pytest.mark.parametrize("mode", ["lru", "clock", "chain"])
@pytest.mark.parametrize("budget,cap", [(20 * 212_000, None), (math.inf, 16)])
def test_head_survives_long_snapshots(mode, budget, cap):
    pc = PrefixCache(_Sized(), 0, budget, max_entries=cap, evict_mode=mode)
    assert _run(pc) == len(HEAD)
    assert pc.bytes <= budget and len(pc.entries) <= (cap or len(pc.entries))


def test_head_yields_when_the_budget_cannot_hold_it():
    pc = PrefixCache(_Sized(), 0, 20 * 212_000, evict_mode="clock")
    _run(pc)
    pc.shrink(0)
    assert not pc.entries and pc.bytes == 0 and not pc.reuse


def test_lone_long_snapshot_stays_beside_the_head():
    pc = PrefixCache(_Sized(), 0, 150_000, evict_mode="clock", lone_slack=2.0)
    assert _run(pc, agents=3) == len(HEAD)
    assert sorted(k[0] for k in pc.entries) == [len(HEAD), 212_000]
