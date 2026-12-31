"""A ragged verify pass may write more rows in every state than its longest draft asked for (graph/flat_rows.grid_width): every lane whose kept rows are
fewer than the rows written rewinds, the longest one that kept all of its drafts included."""
from types import SimpleNamespace

from kyojin_core.spec import batch_runner as BR


def _lane(n):
    return SimpleNamespace(st=SimpleNamespace(n=n, ex=SimpleNamespace(state={}), drop_caps=lambda: None), fed=None)


def test_longest_lane_rewinds_the_rows_of_the_wider_grid(monkeypatch):
    rewound = []
    monkeypatch.setattr(BR, "rewind_rows", lambda states, snaps, keep, rows, replay=None, **kw: (rewound.append((keep, rows)), (False, None))[1])

    def run(lanes, rows, greedy):
        for ln in lanes:
            ln.st.n += 16                                   # the pass took a grid of 16 rows for a longest draft of 10
        return [list(range(len(r))) for r in rows], None

    lanes = [_lane(100), _lane(200)]
    v = BR.SessionVerify(run, lanes=lanes)
    v.ragged = True
    v.spec_verify_bc(None, [list(range(10)), [0, 1, 2]])
    v.commit([9, 1])                                        # the longest lane kept all 10 of its rows
    assert rewound == [(10, 16), (2, 16)]
    assert [ln.st.n for ln in lanes] == [110, 202]
