# SPDX-License-Identifier: MIT
"""The plain step launched before the last one is read (TorchLaneStore.decode over SessionPool.decode_batch(toks=) / launch_ok / give_back): the same tokens as the
step-by-step decode, whatever leaves in between, and a session that stops holds exactly the rows of the tokens it took."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.lane_store_torch import TorchLaneStore  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.graph_engine import make_pick  # noqa: E402

V = 61


class Pool:
    """a session's next logits depend on every token its rows hold"""
    def __init__(self, n, ok=True):
        self.rows, self.ok, self.log = {s: [s + 3] for s in range(n)}, ok, []

    def _graph_ok(self, rows=0):
        return True

    def decode_batch(self, nxt, toks=None):
        self.log.append("fed" if toks is None else "ahead")
        out = {}
        for i, s in enumerate(nxt):
            self.rows[s].append(int(nxt[s] if toks is None else toks[i]))
            g = torch.Generator().manual_seed(hash(tuple(self.rows[s])) % (1 << 31))
            out[s] = torch.randn(V, generator=g)
        return out

    def launch_ok(self, sids):
        return self.ok

    def give_back(self, s):
        self.rows[s].pop()


class Host:
    def __init__(self, n, news, picks, ok=True):
        self.pool, self.stats, self._plain_rt, self._flying, self._bs = Pool(n, ok), {}, {}, None, None
        self.live = [SimpleNamespace(sid=i, nxt=i, dr=None, pick=picks[i], s=SimpleNamespace(max_new=news[i], n_gen=0, out=[])) for i in range(n)]
        self._lanes_set = self.live
        self.all = list(self.live)

    def _lanes(self):
        return tuple(self.live)

    def _round_from(self, dec):
        return 0.0

    def _disarm(self, sid):
        pass


def play(news, sps, ok=True, stop=None, wait_at=None):
    h = Host(len(news), news, [None if sp is None else make_pick(sp) for sp in sps], ok)
    st, k = TorchLaneStore(h), 0
    while h.live:
        k += 1
        late = SimpleNamespace(nxt=None)
        if k == wait_at:
            h._lanes = lambda: (*h.live, late)                       # a prompt waits: nothing is launched past it
        dec = list(h.live)
        for ln, toks in st.decode(dec):
            ln.s.n_gen += 1
            ln.nxt = toks[0]
            ln.s.out.append(toks[0])
            if ln.s.n_gen >= ln.s.max_new or (stop is not None and toks[0] % stop == 0):
                st.flush(ln)
        if k == wait_at:
            assert h._flying is None
            del h._lanes
    assert h._flying is None
    for ln in h.all:
        assert h.pool.rows[ln.sid] == [ln.sid + 3, ln.sid, *ln.s.out[:-1]], ln.sid      # as many rows as tokens fed, no launched row left behind
    return [ln.s.out for ln in h.all], h


GREEDY = [None] * 4
MIXED = [None, Sampling(0.8, 1.0, 0, 0.0, seed=1), Sampling(1.2, 0.9, 20, 0.0, seed=2), Sampling(0.8, 1.0, 0, 0.0, seed=5)]


@pytest.mark.parametrize("sps", [GREEDY, MIXED])
@pytest.mark.parametrize("news,stop", [([12] * 4, None), ([3, 9, 5, 14], None), ([20] * 4, 7), ([1, 3, 4, 6], None)])
def test_the_same_tokens_as_step_by_step(sps, news, stop):
    ref, h0 = play(news, sps, ok=False, stop=stop)
    got, h = play(news, sps, stop=stop)
    assert got == ref
    assert "ahead" not in h0.pool.log and "ahead" in h.pool.log


def test_a_steady_batch_is_fed_once():
    _, h = play([16] * 4, GREEDY)
    assert h.pool.log == ["fed"] + ["ahead"] * 15                    # nothing launched past the last token


def test_a_waiting_prompt_stops_the_launches():
    got, _ = play([12] * 4, GREEDY, wait_at=5)
    assert got == play([12] * 4, GREEDY, ok=False)[0]


def test_a_host_pick_is_never_launched_past():
    pk = make_pick(Sampling(0.9, 1.0, 0, 0.0, seed=3))
    h = Host(2, [6, 6], [None, lambda row: int(row.argmax())])
    st = TorchLaneStore(h)
    st.decode(list(h.live))
    assert h._flying is None and h.pool.log == ["fed"]
    h = Host(2, [6, 6], [None, pk])
    TorchLaneStore(h).decode(list(h.live))
    assert h._flying is not None


def test_a_queued_run_keeps_its_host_rows():
    from kyojin_core.engine.graph_decode_ops import Round
    r = Round.__new__(Round)
    r._h, r._h2, r._hs, r._hs2 = "a", "b", "c", "d"
    r.turn()
    assert (r._h, r._hs) == ("b", "d")
    r.turn()
    assert (r._h, r._hs) == ("a", "c")


@pytest.mark.parametrize("probe", [False, True])
def test_plain_lanes_leave_their_drafters_unless_a_probe_is_due(probe):
    """a drafter follows every row, so no step can be launched ahead: a batch that decodes plain leaves them, one with a probe due keeps them.
    Left, not destroyed: the session keeps its drafter, or the next wave on this prefix has none to continue or clone and stays plain"""
    from kyojin_core.spec.policy import AdaptGate
    h, gate = Host(4, [12] * 4, GREEDY), AdaptGate()
    lost = []
    h._bs_gates, h._drafter_lost = {"adapt": gate}, lost.append
    for sl in h.live:
        sl.dr = SimpleNamespace(slot_head=True)
    if probe:
        for _ in range(3000):
            gate.ran(4, 0.004)
            if gate.open(4):
                break
    else:
        for _ in range(3):
            gate.ran(4, 0.004)
        assert not gate.skip(4)
        for _ in range(gate.STEADY):
            gate.observe(4, True, 4, 16, 0.012, True)
    st = TorchLaneStore(h)
    st.decode(list(h.live))
    assert gate.open(4) == probe
    assert [sl.dr is not None for sl in h.live] == [probe] * 4 and (h._flying is None) == probe
    assert not lost
    st._drop_drafters(list(h.live))                                    # no device memory for one draft a lane: the drafters go for good
    assert len(lost) == (4 if probe else 0) and all(sl.dr is None for sl in h.live)


def test_rounds_no_lane_could_draft_do_not_spend_the_first_probe():
    """2 users stayed plain: the lanes whose drafters had gone used up the width's wait, so the next pair was never probed"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate()
    for _ in range(200):                                              # 4 s of plain rounds with a lane that has no drafter
        g.ran(2, 0.02, able=False)
    assert g.open(2) and not g.ad[2].get("probed") and not g.skip(2)   # the first set that can draft is probed


def test_a_round_a_drafter_followed_does_not_raise_the_plain_price():
    """it is not launched ahead: taken as the price, drafts slower than plain would pass for a win"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate()
    for _ in range(3):
        g.ran(2, 0.022)
    for _ in range(9):
        g.ran(2, 0.036, followed=True)
    assert g.ad[2]["t_plain"] == 0.022
