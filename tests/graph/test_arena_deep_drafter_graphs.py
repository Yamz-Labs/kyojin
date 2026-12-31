# SPDX-License-Identifier: MIT
"""A deep block drafter (16 verify rows) over a pool of KV stores alone verifies over the slot arena: which lanes are live never makes a new verify graph
(one per row bucket and row total, kept across joins and leaves), and giving the speculative graphs back (out of memory, vision, reset) drops them all."""
import types

import pytest

pytest.importorskip("torch")

from kyojin_core.backends.cuda import graph_decode  # noqa: E402
from kyojin_core.graph import arena  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server import batch_engine  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextHead  # noqa: E402
from kyojin_core.spec.heads.pack_heads import BoundHead  # noqa: E402

M = 16


class _Arena:
    """SlotArena's refusal and planning over KV stores alone; every session holds its slot"""
    max_pos = off_why = None
    S, dummy, most_rows = 9, 9, 16
    rows_refusal = arena.SlotArena.rows_refusal

    def __init__(self, *a):
        self.fixed, self.rows, self.slot = {}, 1, {s: s - 1 for s in range(1, 9)}

    def why_not(self, be, ex):
        return None

    def plan(self, ex, rows):
        self.rows = rows
        return self.rows_refusal(rows) is None

    def ready(self, sid, ex):
        return True


def test_lane_changes_reuse_the_arena_verify_graphs_and_a_free_drops_them(monkeypatch):
    made = []

    def graph(ex0, ar, bucket, warmups=1, rows=1, wrap=None, total=None):
        made.append((bucket, rows, total))
        return types.SimpleNamespace(rows_meta=None)

    monkeypatch.delenv("KYOJIN_SLOT_ARENA", raising=False)
    monkeypatch.setattr(graph_decode, "ArenaGraphDecode", graph)
    monkeypatch.setattr(arena, "enabled", lambda: True)
    monkeypatch.setattr(arena, "spec_enabled", lambda: True)
    monkeypatch.setattr(arena, "SlotArena", _Arena)
    monkeypatch.setattr(batch_engine, "_arena_enabled", lambda: True)
    monkeypatch.setattr(batch_engine._caps, "alloc_free_bytes", lambda *a: 1 << 40)
    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(g=None, be=None, dev="cpu", max_sessions=9, max_ctx=64, arena_rows=None, spec_head=(lambda: types.SimpleNamespace(depth=M - 1), []),
                         sess={s: {"ex": types.SimpleNamespace(rope_delta=0)} for s in range(1, 9)})
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.pool, eng.stats, eng._bs, eng._flying = pool, {}, None, None
    drafter = type("Ctx", (), {"batch_draft": LoopBatchDraft, "depth": M - 1})

    def rounds(sids):
        dec = [types.SimpleNamespace(sid=s, dr=drafter()) for s in sids]
        bs = eng._arena_bs(dec, sids, M, M - 1)
        assert bs is not None, eng.__dict__.get("_abad")
        assert bs["sids"] == sids and bs["arena"]
        for rows in (M, M // 2):
            bs["mk_view"](rows)

    rounds((1, 2, 3, 4, 5, 6, 7, 8))
    rounds((1, 2, 3, 4, 5, 6, 7))
    assert made == [(8, M, None), (8, M // 2, None)]                  # 7 of the 8 lanes: the bucket's own graphs
    for sids in ((2, 3, 4, 5, 6, 8), (1, 3, 4), (5, 6, 7), (2, 8), (7, 1)):
        rounds(sids)
    assert sorted(made) == sorted((b, r, None) for b in (8, 4, 2) for r in (M, M // 2))
    n = len(made)
    rounds((8, 6, 4, 2))                                              # another subset, another order
    assert len(made) == n
    eng._free_spec_graphs()
    assert all(not k["vg"] and k["bd"] is None for k in eng._abk.values())
    rounds((1, 2))
    assert len(made) == n + 2                                         # captured again once the memory was given back


def test_freeing_the_speculative_graphs_drops_the_pool_heads_captured_passes():
    head = ContextHead.__new__(ContextHead)
    head.OPS = "torch"
    head._g, head._ran, head._behind = {("many", 2): object()}, object(), object()
    bound = BoundHead(head, ("hn",), 15, 16, "a head")
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.pool = types.SimpleNamespace(spec_head=(bound.new, ["hn"]))
    eng._bs, emptied = None, []
    eng._empty_cache = lambda: emptied.append(1)
    eng._free_spec_graphs()
    assert head._g is None and head._ran is None and head._behind is None and emptied
    eng._free_spec_graphs()                                           # nothing held: nothing to do twice
    eng.pool.spec_head = (lambda: None, ["hn"])                      # a factory of no bound head
    eng._free_spec_graphs()
