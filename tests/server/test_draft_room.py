# SPDX-License-Identifier: MIT
"""Device memory admission of batched drafting (server/batch_vram.DraftRoom): pure arithmetic, no torch."""
import pytest

from kyojin_core.server.batch_vram import DraftRoom

M, MiB = DraftRoom.MARGIN, 1 << 20


def test_drafting_takes_only_what_plain_decode_does_not_need():
    r = DraftRoom()
    assert r.rows(M, 0, False) == 0 and r.rows(M - MiB, 0, False) == 0
    assert r.rows(M + 64 * r.ROW_PRIOR, 0, False) == 64
    assert r.rows(M + 64 * r.ROW_PRIOR, 32 * r.ROW_PRIOR, False) == 32          # what the lanes still grow by is not free
    assert r.rows(M + r.CAPTURE_PRIOR + 8 * r.ROW_PRIOR, 0, True) == 8          # nor what a capture will keep


def test_measured_rounds_replace_the_priors():
    r = DraftRoom()
    r.observe(rows=64, a0=100 * MiB, a1=110 * MiB, peak=238 * MiB, built=False)
    assert r.row == 2 * MiB and r.rows(M + 128 * MiB, 0, False) == 64
    r.observe(rows=64, a0=0, a1=40 * MiB, peak=900 * MiB, built=True)          # a capture's peak is no row workspace
    assert r.row == 2 * MiB and r.capture == 40 * MiB
    r.observe(rows=64, a0=0, a1=0, peak=64 * MiB, built=False)                  # the largest seen stays
    assert r.row == 2 * MiB


def test_only_the_last_rounds_own_cache_counts_as_free():
    r = DraftRoom()
    assert r.free(100 * MiB, 900 * MiB) == 100 * MiB                           # nothing drafted yet: cached pieces are not counted
    r.observe(rows=64, a0=0, a1=0, peak=140 * MiB, built=False)
    assert r.free(100 * MiB, 900 * MiB) == 240 * MiB and r.free(100 * MiB, 40 * MiB) == 140 * MiB


def test_a_new_lane_takes_a_drafter_only_with_room(monkeypatch):
    """others live and no row left: the drafting graphs go first, then the answer is read again; a lone lane is never asked"""
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine as E
    dropped, reads = [], []

    class Host:
        act = {1: object()}
        _dead_gen = 1
        _free_spec_graphs = lambda self: dropped.append("graphs")
        _empty_cache = lambda self: dropped.append("cache")
        _reclaim_dead, _draft_rows_reclaimed = E._reclaim_dead, E._draft_rows_reclaimed

        def _draft_rows_free(self, capture):
            return reads.pop(0)

        _draft_lack = lambda self: None                                         # no kept session to give (test_vram_reclaim)

    h = Host()
    reads[:] = [None]
    assert E._drafter_room(h) and not dropped                                   # no accelerator
    reads[:] = [40]
    assert E._drafter_room(h) and not dropped                                   # room: nothing collected, nothing dropped
    reads[:] = [0, 40]
    assert E._drafter_room(h) and dropped == ["cache"]                          # dead memory was enough: the held graphs stay
    del dropped[:]
    reads[:] = [0, 0, 40]
    assert E._drafter_room(h) and dropped == ["cache", "graphs", "cache"]
    reads[:] = [0, 0, 0]
    assert not E._drafter_room(h)
    h.act, reads[:] = {}, []
    assert E._drafter_room(h)


def test_dead_memory_is_collected_before_the_room_is_read_again(monkeypatch):
    """a dropped graph held by a reference cycle counts as free only after a collector pass"""
    pytest.importorskip("torch")
    import gc
    import weakref
    from kyojin_core.server.batch_engine import BatchGraphEngine as E

    class Graph:
        pass

    g = Graph()
    g.me = g
    alive = weakref.ref(g)
    del g

    class Host:
        _empty_cache = lambda self: None
        _reclaim_dead = E._reclaim_dead
        _dead_gen = 1

        def _draft_rows_free(self, capture):
            return 0 if alive() is not None else 64

    was = gc.isenabled()
    gc.disable()
    try:
        assert E._draft_rows_reclaimed(Host(), True, 8) == 64
    finally:
        if was:
            gc.enable()
