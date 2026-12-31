"""spec.round.run_batch(drafts="device") over spec.batch_spec.DeviceVerify: the backend drafts on its device, extends the rows in place from its one
host sync, the stop cut (keep=) sets what the commit keeps, frozen batch rows ride along, sampled rows come back as the target row they imply."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec import sampler as rejection
from kyojin_core.spec.batch_spec import DeviceRows, DeviceVerify, VerifyGraphs
from kyojin_core.spec.round import SpecState, run_batch

V = 16


class _Draft:
    def __init__(self, dd):
        self.dd, self.last_ps = torch.tensor(dd), None

    def run(self, pend):
        assert len(pend) == self.dd.shape[0]
        return self.dd


class _Verify:
    """target argmax of batch row r, position m = tgt[r][m]; tap 'hn' = r * 100 + m"""
    def __init__(self, tgt):
        self.tgt, self.seen = tgt, None

    def run(self, vt, p0s):
        self.seen = (vt.tolist(), list(p0s))
        N, M = vt.shape
        lg = torch.zeros(N * M, V)
        for r in range(N):
            for m in range(M):
                lg[r * M + m, self.tgt[r][m]] = 1.0
        self.hn = torch.tensor([[[float(r * 100 + m)] for m in range(M)] for r in range(N)]).reshape(N * M, 1)
        return lg

    def outputs(self):
        return {"hn": self.hn}


class _Head:
    def __init__(self):
        self.fed, self.pushed = [], []

    def feed(self, rows):
        self.fed.append(rows.reshape(-1).tolist())

    def push(self, em):
        self.pushed.append(list(em))


class _Ex:
    state = {}


def _dv(dd, tgt):
    bv = _Verify(tgt)
    dv = DeviceVerify([_Ex(), _Ex(), _Ex()], _Draft(dd), lambda ks: (bv, max(ks) + 1, False), torch.zeros(3, 1, dtype=torch.long), torch.zeros(3, 1, dtype=torch.long), ("hn",))
    return dv, bv


def test_device_drafts_extend_rows_and_frozen_row_rides_along():
    dd = [[5, 6, 7], [1, 2, 3], [9, 9, 9]]
    tgt = [[5, 6, 8, 0], [4, 0, 0, 0], [0, 0, 0, 0]]               # row 0 accepts 2, row 1 accepts 0, row 2 frozen
    dv, bv = _dv(dd, tgt)
    heads = [_Head(), _Head(), _Head()]
    sts = [SpecState(drafter=h) for h in heads]
    bc = DeviceRows([0, 1], [None] * 3, [10, 20, 30], [11, 21, 31], drafters=heads)
    res = run_batch(dv, bc, [(None, sts[0], 11, 99, 0), (None, sts[1], 21, 99, 0)], drafts="device")
    assert bv.seen == ([[11, 5, 6, 7], [21, 1, 2, 3], [31, 9, 9, 9]], [10, 20, 30])
    assert [(r.emitted, r.drafted, r.accepted) for r in res] == [([5, 6, 8], 3, 2), ([4], 3, 0)]
    assert heads[0].fed == [[0.0, 1.0, 2.0]] and heads[1].fed == [[100.0]] and heads[2].fed == []
    assert heads[0].pushed == [[5, 6, 8]] and heads[2].pushed == []
    assert (sts[0].rounds, sts[0].drafted, sts[0].accepted, sts[0].plain_rows) == (1, 3, 2, 0)


def test_keep_cuts_at_stop_and_the_commit_keeps_only_that():
    dv, bv = _dv([[5, 6, 7], [1, 2, 3], [0, 0, 0]], [[5, 6, 7, 8], [1, 2, 3, 4], [0, 0, 0, 0]])
    heads = [_Head(), _Head(), _Head()]
    bc = DeviceRows([0, 1], [None] * 3, [0, 0, 0], [1, 1, 1], drafters=heads)
    res = run_batch(dv, bc, [(None, SpecState(drafter=heads[0]), 1, 99, 0), (None, SpecState(drafter=heads[1]), 1, 99, 0)],
                    drafts="device", keep=lambda j, em: em[:em.index(6) + 1] if 6 in em else em)
    assert [r.emitted for r in res] == [[5, 6], [1, 2, 3, 4]]
    assert heads[0].fed == [[0.0, 1.0]] and len(heads[1].fed[0]) == 4


PICK = SimpleNamespace(took=lambda n: None)                         # a sampled request's picker


def test_width_and_sampled_row_as_implied_target_row(monkeypatch):
    calls = []

    def fake_pick(logits, d, pick, late=None, at=None):
        calls.append((tuple(logits.shape), d.tolist(), pick))
        return torch.tensor([5, 13, 13])                            # accept 1 draft, draw 13

    monkeypatch.setattr(rejection, "target_row", fake_pick)
    dv, bv = _dv([[5, 6, 7], [1, 2, 3], [0, 0, 0]], [[5, 0, 0], [1, 2, 0], [0, 0, 0]])
    heads = [_Head(), _Head(), _Head()]
    bc = DeviceRows([0, 1], [None] * 3, [0, 0, 0], [1, 1, 1], picks=[PICK, None, None], drafters=heads, plan=lambda ps: [2, 2, 2])
    res = run_batch(dv, bc, [(None, SpecState(drafter=heads[0]), 1, 99, 0), (None, SpecState(drafter=heads[1]), 1, 99, 0)], drafts="device")
    assert calls == [((3, V), [5, 6], PICK)] and bc.ks == [2, 2, 2]
    assert [(r.emitted, r.drafted, r.accepted) for r in res] == [([5, 13], 2, 1), ([1, 2, 0], 2, 2)]


class _FlatVerify(_Verify):
    """the same target over flat rows: session r owns ks[r] + 1 of them; `spare` rows more at the end"""
    def run(self, vt, p0s, ks=None):
        rows = [(r, m) for r, k in enumerate(ks) for m in range(k + 1)] + [(0, 0)] * 2
        self.seen, self.ks = [[int(vt[r, m]) for m in range(k + 1)] for r, k in enumerate(ks)], list(ks)
        lg = torch.zeros(len(rows), V)
        for i, (r, m) in enumerate(rows):
            lg[i, self.tgt[r][m]] = 1.0
        self.hn = torch.tensor([[float(r * 100 + m)] for r, m in rows])
        return lg


def _flat_dv(dd, tgt, bd=None):
    bv = _FlatVerify(tgt)
    z = lambda: torch.zeros(3, 1, dtype=torch.long)
    return DeviceVerify([_Ex(), _Ex(), _Ex()], bd or _Draft(dd), lambda ks: (bv, 4, True), z(), z(), ("hn",)), bv


def test_every_row_brings_its_own_number_of_drafts(monkeypatch):
    monkeypatch.setattr(rejection, "target_row", lambda lg, d, pick, late=None, at=None: torch.tensor([9]) if not len(d) else torch.tensor([1, 13, 13]))
    for picks in (None, [None, None, PICK]):
        dv, bv = _flat_dv([[5, 6, 7], [1, 2, 3], [1, 9, 9]], [[5, 6, 8, 0], [4, 0, 0, 0], [1, 7, 0, 0]])
        heads = [_Head(), _Head(), _Head()]
        bc = DeviceRows([0, 1, 2], [None] * 3, [10, 20, 30], [11, 21, 31], picks=picks, drafters=heads, plan=lambda ps: [3, 0, 1])
        res = run_batch(dv, bc, [(None, SpecState(drafter=h), t, 99, 0) for h, t in zip(heads, (11, 21, 31))], drafts="device")
        assert bv.seen == [[11, 5, 6, 7], [21], [31, 1]] and bc.ks == [3, 0, 1]
        assert [(r.emitted, r.drafted, r.accepted) for r in res] == [([5, 6, 8], 3, 2), ([4], 0, 0), ([1, 7 if picks is None else 13], 1, 1)]
        assert [h.fed for h in heads] == [[[0.0, 1.0, 2.0]], [[100.0]], [[200.0, 201.0]]]


def test_the_drafter_runs_for_the_rows_that_get_drafts_only():
    class Some(_Draft):
        SUBSET = True

        def run(self, pend, who=None):
            self.who, self.last_ps = who, [[0.9, 0.2, 0.1]] * len(pend)
            assert pend == ["b", "c"]
            return self.dd[who]
    asked = []

    def plan(ps):
        asked.append(ps)
        return [0, 3, 3] if ps is None else [0, 3, 1]
    bd = Some([[5, 6, 7], [1, 2, 3], [1, 9, 9]])
    dv, bv = _flat_dv(None, [[5, 0, 0, 0], [1, 2, 3, 4], [1, 7, 0, 0]], bd)
    heads = [_Head(), _Head(), _Head()]
    bc = DeviceRows([0, 1, 2], ["a", "b", "c"], [10, 20, 30], [11, 21, 31], drafters=heads, plan=plan)
    res = run_batch(dv, bc, [(None, SpecState(drafter=h), t, 99, 0) for h, t in zip(heads, (11, 21, 31))], drafts="device")
    assert bd.who == [1, 2] and asked == [None, [[], [0.9, 0.2, 0.1], [0.9, 0.2, 0.1]]]
    assert bv.seen == [[11], [21, 1, 2, 3], [31, 1]] and [r.emitted for r in res] == [[5], [1, 2, 3, 4], [1, 7]]


def test_the_graphs_of_a_set_are_as_many_as_the_equal_lengths():
    made = []
    vg = VerifyGraphs(lambda rows, total: made.append((rows, total)) or (rows, total), 8, 4)
    assert vg.totals == [16, 24, 40] and [vg.rows_run(n) for n in (9, 16, 17, 25)] == [16, 16, 24, 40]
    assert vg.get([4] * 8)[1:] == (5, False)
    assert vg.get([4, 4, 0, 0, 0, 0, 0, 0])[1:] == (5, True) == vg.get([1, 0, 0, 0, 0, 0, 0, 3])[1:]
    assert vg.get([4, 4, 4, 4, 1, 0, 0, 0])[1:] == (5, False)          # past the half: every session's rows are there
    assert vg.get([0] * 8)[1:] == (1, False)
    assert made == [(5, None), (5, 16), (1, None)]
    assert vg.get([2] * 8)[1:] == (3, False) and vg.get([1] * 8)[1:] == (5, True)      # equal: its own rows, unless the total has a flat graph
    assert vg.get([4, 4, 1, 1, 0, 0, 0, 0])[1:] == (5, True) == vg.get([2] * 8)[1:]     # shared out unequally: the flat graph takes its place
    assert sorted(vg.graphs, key=str) == [(1, None), (5, 16), (5, 24), (5, None)]
    arena = {(5, 16): "g"}
    assert VerifyGraphs(lambda *k: k, 8, 4, held=arena).get([1] * 8)[1:] == (5, True)


def test_held_graphs_are_one_per_total_whatever_the_length():
    """a slot arena's graphs outlive the sessions and the round's length follows its drafts: a new length or a new share brings no new graph"""
    held = {}

    def make(rows, total):
        held[rows, total] = (rows, total)
        return rows, total
    vg = VerifyGraphs(make, 8, 4, held=held)
    for cap in (1, 2, 3, 4):
        for ks in ([1] * 8, [1, 1, 1, 1, 0, 0, 0, 0], [2] * 8, [4, 4, 1, 1, 0, 0, 0, 0], [4] * 8, [0] * 8):
            vg.get([min(k, cap) for k in ks], cap)
    assert sorted(held, key=str) == [(1, None), (5, 16), (5, 24), (5, None)]


def test_a_later_round_sees_the_graphs_the_arena_kept():
    """every arena round makes its set of graphs anew: on a full card a length may only run if its graph is seen to be there"""
    held = {}

    def make(rows, total):
        held[rows, total] = "g"
        return "g"
    VerifyGraphs(make, 4, 15, held=held).get([3] * 4, 7)
    later = VerifyGraphs(make, 4, 15, held=held)
    assert later.holds([3] * 4, 7) and not later.has([3] * 4, 7) and not later.holds([7] * 4, 15)


def test_an_arena_without_draft_probabilities_keeps_its_narrow_graphs():
    """equal counts only (a head without probabilities): count + 1 rows a session in the state blocks, not kmax + 1"""
    shared = [False]
    vg = VerifyGraphs(lambda *k: k, 4, 3, held={}, shared=lambda: shared[0])
    assert vg.key([1] * 4, 3) == (2, None)
    shared[0] = True
    assert vg.key([1] * 4, 3) == (4, 8)
