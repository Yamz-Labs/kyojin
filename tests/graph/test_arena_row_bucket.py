"""The row bucket of a slot-arena graph: the next power of two, never past the lanes the server plans."""
from __future__ import annotations

import pytest

from kyojin_core.graph.arena import row_bucket


@pytest.mark.parametrize("n, lanes, want", [
    (1, 10, 1), (2, 10, 2), (3, 10, 4), (5, 10, 8), (8, 10, 8),
    (9, 10, 10), (10, 10, 10),                # ten lanes: no row for the pool's spare session
    (9, 16, 16), (17, 32, 32),
    (11, 10, 11),                             # more sessions than lanes (the pool's spare one): their own rows
])
def test_bucket_never_passes_the_planned_lanes(n, lanes, want):
    assert row_bucket(n, lanes) == want


@pytest.mark.parametrize("planned, want", [(10, 10), (None, 11)])
def test_the_pool_buckets_by_its_planned_lanes(planned, want):
    from kyojin_core.graph.sessions import SessionPool
    pool = object.__new__(SessionPool)
    pool.max_sessions, pool.planned_lanes = 11, planned
    assert pool.arena_bucket(10) == want
