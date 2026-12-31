"""a plain step of one session runs on that session's own graph; the slot arena takes two rows and more"""
import pytest

from kyojin_core.graph.sessions import SessionPool


class _Asked(Exception):
    pass


def _pool():
    pytest.importorskip("torch")
    pool = SessionPool.__new__(SessionPool)
    pool._graph_ok = lambda rows=0: True
    pool.asked = []

    def arena(sids, nxt, toks=None):
        pool.asked.append(list(sids))
        return {}

    def per_set(sids):
        raise _Asked

    pool._arena_decode, pool._row_groups = arena, per_set
    return pool


def test_one_row_does_not_ask_the_arena():
    pool = _pool()
    try:
        pool._decode_batch_graph([1], {1: 7})
    except _Asked:
        pass
    assert pool.asked == []


def test_two_rows_take_the_arena():
    pool = _pool()
    assert pool._decode_batch_graph([1, 2], {1: 7, 2: 8}) == {}
    assert pool.asked == [[1, 2]]
