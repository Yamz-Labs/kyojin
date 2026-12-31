"""a plain step through the slot arena hands every session its tap row: a drafter that misses one row pairs every later token with the row before it and drafts the token it starts from"""
import types

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from kyojin_core.backends.cuda import graph_decode as G  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402


class _Arena:
    """a bucket of 4 rows: the live sessions first, then the pad rows; its outputs are static buffers"""

    def __init__(self, ex, ar, B):
        self.o = {"logits": torch.zeros(B, 5), "h": torch.zeros(B, 3)}

    def run(self, toks, poss):
        for i, (t, p) in enumerate(zip(toks, poss)):
            self.o["logits"][i], self.o["h"][i] = float(t), float(100 * t + p)
        return self.o["logits"][:len(toks)]

    def outputs(self):
        return self.o


@pytest.mark.parametrize("bound", ["pool", "session", None])
def test_plain_arena_step_keeps_the_tap_row_of_each_session(monkeypatch, bound):
    monkeypatch.setattr(G, "ArenaGraphDecode", _Arena)
    pool = SessionPool.__new__(SessionPool)
    ex = {s: types.SimpleNamespace(rope_delta=0, taps=["h"] if bound == "session" else None) for s in (1, 2, 3)}
    ar = types.SimpleNamespace(slot={1: 0, 2: 1, 3: 2}, off_why=None)
    pool.__dict__.update(framework="torch", max_sessions=4, max_ctx=64, spec_head=(None, ["h"]) if bound == "pool" else None, _last_taps={}, _ag={},
                         sess={s: {"ex": ex[s], "pos": 10 * s, "logits": None} for s in ex})
    pool.arena_get, pool.arena_arm, pool.arena_adopt = (lambda sids: ar), (lambda sids: None), (lambda *a: True)
    pool._arena_decode([1, 2, 3], {1: 7, 2: 8, 3: 9})
    first = dict(pool._last_taps)
    pool._arena_decode([1, 2, 3], {1: 4, 2: 5, 3: 6})
    assert [pool.sess[s]["pos"] for s in (1, 2, 3)] == [12, 22, 32]
    if bound is None:
        assert not first and not pool._last_taps
        return
    assert {s: t.tolist() for s, t in first.items()} == {1: [[710.0] * 3], 2: [[820.0] * 3], 3: [[930.0] * 3]}       # not overwritten by the next step
    assert {s: t.tolist() for s, t in pool._last_taps.items()} == {1: [[411.0] * 3], 2: [[521.0] * 3], 3: [[631.0] * 3]}
