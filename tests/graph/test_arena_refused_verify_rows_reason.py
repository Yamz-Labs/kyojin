# SPDX-License-Identifier: MIT
"""A drafter of more verify rows than the rewind records of a pool with fixed buffers hold (16: a block drafter of depth 15): the arena is planned with
one-row slots for the plain steps, and the first drafted round says why it stays off the arena (not "arena rows 1 != verify rows 16"). KV stores alone
have no records: the arena is sized for the 16 rows."""
import types

import pytest

pytest.importorskip("torch")

from kyojin_core.graph import arena  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server import batch_engine  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import batch_spec  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402


class _Arena:
    """SlotArena's refusal and planning, without device state"""
    max_pos = off_why = None
    S, most_rows = 3, 16
    rows_refusal = arena.SlotArena.rows_refusal

    fixed_names = {"q": ("tail_k",)}                               # a buffer of its own a slot, rewound by records

    def __init__(self, *a):
        self.fixed, self.rows = dict(self.fixed_names), 1

    def why_not(self, be, ex):
        return None

    def plan(self, ex, rows):
        self.rows = rows
        return self.rows_refusal(rows) is None

    def ready(self, sid, ex):
        return False


def _engine(monkeypatch, env, fixed=True):
    monkeypatch.delenv("KYOJIN_SLOT_ARENA", raising=False)
    if env:
        monkeypatch.setenv("KYOJIN_SLOT_ARENA", env)
    monkeypatch.setattr(arena, "enabled", lambda: True)
    monkeypatch.setattr(batch_engine, "_arena_enabled", lambda: True)
    monkeypatch.setattr(arena, "spec_enabled", lambda: True)
    monkeypatch.setattr(arena, "SlotArena", _Arena)
    monkeypatch.setattr(_Arena, "fixed_names", {"q": ("tail_k",)} if fixed else {})
    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(g=None, be=None, dev="cpu", max_sessions=3, max_ctx=64, sess={1: {"ex": object()}, 2: {"ex": object()}}, arena_rows=None,
                         spec_head=(lambda: types.SimpleNamespace(depth=15), []))
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.pool, eng.stats = pool, {}
    dec = [types.SimpleNamespace(sid=s, dr=type("Ctx", (), {"batch_draft": LoopBatchDraft})()) for s in (1, 2)]     # a block drafter over its own context
    return eng, pool, dec


def test_the_refusal_names_the_verify_rows(monkeypatch):
    eng, pool, dec = _engine(monkeypatch, None)
    assert pool.arena_get([1]).rows == 1                                # the plain step that creates the arena
    assert eng._arena_bs(dec, [1, 2], 16, 15) is None
    assert eng._abad == "16 verify rows: the rewind records take 8"


@pytest.mark.parametrize("env", [None, "1"])
def test_kv_stores_alone_size_the_arena_for_the_verify_rows(monkeypatch, env):
    eng, pool, dec = _engine(monkeypatch, env, fixed=False)
    assert pool.arena_get([1]).rows == 16 == pool.arena_rows
    monkeypatch.setattr(batch_spec, "spec_fits_delta", lambda *a, **k: False)     # stop at the first step past the sizing check: admitting the sessions
    monkeypatch.setattr(BatchGraphEngine, "_slot_target", lambda self, sl: 0)
    assert eng._arena_bs(dec, [1, 2], 16, 15) is None
    assert eng._bs_no_fit == (1, 2) and "_abad" not in eng.__dict__


def test_spec_arena_off_falls_back_to_per_set_without_disabling_plain_arena(monkeypatch):
    eng, pool, dec = _engine(monkeypatch, None)
    monkeypatch.setattr(arena, "spec_enabled", lambda: False)           # ROCm by default: spec rounds use per-set graphs, plain arena stays ON
    assert pool.arena_get([1]).rows == 1
    assert eng._arena_bs(dec, [1, 2], 16, 15) is None
    assert not pool.__dict__.get("arena_plain_off", False) and "_abad" not in eng.__dict__
