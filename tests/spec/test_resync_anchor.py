"""A lane that decoded plain gets its drafts back after the replay of its rows, whatever the replay's length: a cut prompt pass (CED) returns the
taps of its tail rows only, the drafter starts over from them and still has to know the pending token. No model, no array library but numpy."""
import contextlib
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kyojin_core.backends import lane_store_mlx as LSM
from kyojin_core.engine.state_iface import DraftHeadIface
from kyojin_core.spec import lane_rounds
from kyojin_core.spec.heads.context_drafter import ContextDrafter

TAIL, G0 = 128, 300


class Head(DraftHeadIface):
    """the context contract of the real heads: rows arrive in order, or first at any position; no draft unless the context ends at the anchor"""
    OPS, depth, max_draft = "mlx", 3, 3
    new_state = staticmethod(lambda: NS(n_ctx=0))
    clear = staticmethod(lambda st: setattr(st, "n_ctx", 0))

    def observe(self, st, taps, pos0=None):
        p0 = st.n_ctx if pos0 is None else int(pos0)
        assert st.n_ctx in (0, p0)
        st.n_ctx = p0 + len(taps)

    def draft(self, st, anchor, pos, depth):
        return [anchor + 1 + j for j in range(depth)] if pos == st.n_ctx else []


@pytest.mark.parametrize("gap", [1, TAIL, TAIL + 1, 400])
def test_a_replay_of_any_length_leaves_the_drafter_at_its_anchor(monkeypatch, gap):
    monkeypatch.setattr(LSM, "mlx_memory", NS(prefill_piece=lambda n, rows=0: contextlib.nullcontext(), piece_rows=lambda r: r))
    monkeypatch.setattr(lane_rounds, "_lane_spec", lambda st: None)
    n = G0 + gap
    fed, dr = list(range(n)), ContextDrafter(Head())
    dr.reset(fed[:G0])
    dr.feed(np.arange(G0), 0)
    dr.push([*fed[G0:], n])                                  # the plain rounds hand each token to the drafter, the pending one last
    ln = NS(s=NS(vl=None), dr=dr, dr_gap0=G0, dr_snap=1, fed=fed, nxt=n, st=NS(n=n, restore=lambda snap: None), tt=None, gap_clear=lambda: None)

    def fail(lanes, exc, what):
        raise exc
    host = NS(BD=NS(batch_prefill=lambda lanes, parts, head: (None, [np.array(p[-TAIL:]) for p in parts])), _C=lambda: 4096, win=TAIL,
              engine=NS(stats={"batch_spec_resynced": 0}), _fail=fail)
    assert LSM.MlxLaneStore(host).resync([ln])
    assert dr.pending() == n and dr.propose(3) == [n + 1, n + 2, n + 3]
