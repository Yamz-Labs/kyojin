"""Head catch-up after the controller's off rounds (GraphSpec + SpecController).

A lazy head (MtpDrafter / PackMTPDrafter: feed() only queues the rows, the next draft commits them) pays, at the first draft after N off
rounds, the commit of every queued row. Charged to the draft clock, that catch-up made each probe burst lose (the interval doubles, the backlog
grows with it): once off, spec never came back (Hy4 Strix: 21 verify rounds out of 238). With the drafter's absorb() called before the timed
draft, the probe is judged on a steady round and spec comes back when acceptance rises; the catch-up is in stats() as its own field.
Virtual clock (tests/spec/test_spec_controller.py world). Greedy text is the plain text in every arm."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from tests.spec.test_spec_controller import Clock, Cost, Ex, NoConf, plain  # noqa: E402

ROW_MS = 6.0          # head commit cost per queued row (one MTP layer row)
N_LOW = 260           # acceptance ~0 until the text has this many tokens, then high


def acc(j, n):
    return 0.02 if n < N_LOW else 0.9


class TapEx(Ex):
    def run(self, tokens, pos, head_rows="last"):
        o = super().run(tokens, pos, head_rows)
        o["h"] = torch.zeros(int(tokens.numel()), 1)
        return o


class LazyHead(NoConf):
    """feed() queues rows; propose() commits the queue (ROW_MS per row) then drafts; absorb() commits a long queue but its last row"""
    def __init__(self, *a, absorb=True, **k):
        super().__init__(*a, **k)
        self.q, self.committed = 0, 0
        if not absorb:
            self.absorb = None

    def reset(self, ids):
        super().reset(ids)
        self.q = 0

    def prefill_chunk(self, taps, start):
        pass

    def feed(self, taps):
        if taps is not None:
            self.q += int(taps.shape[0])

    def absorb(self):
        if self.q <= self.depth + 1:
            return 0
        n = self.q - 1
        self.clock.t += ROW_MS * n * 1e-3
        self.q, self.committed = 1, self.committed + n
        return n

    def propose(self, k):
        self.clock.t += ROW_MS * self.q * 1e-3
        self.committed += self.q
        self.q = 0
        return super().propose(k)


def _run(monkeypatch, absorb, n_new=900):
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "1")
    monkeypatch.setitem(__import__("kyojin_core.spec.policy", fromlist=["DEFAULTS"]).DEFAULTS, "maxd", 3)
    monkeypatch.setitem(__import__("kyojin_core.spec.policy", fromlist=["DEFAULTS"]).DEFAULTS, "ng_match", 0)
    clock, cost = Clock(), Cost(v1=20.0, jump=25.0, slope=0.7, fill=4.0, step=1.5)
    dr = LazyHead(clock, cost, acc, depth=3, seed=1)
    if not absorb:
        dr.absorb = None
    gs = gsm.GraphSpec(TapEx(clock, cost), dr, ["h"], depth=3, graph=False)
    ids = [5, 9, 2]
    out = gs.generate(ids, n_new)
    assert out == plain(ids, n_new)
    return gs, gs.pstats


def test_probe_comes_back_after_the_catch_up_is_split(monkeypatch):
    gs, st = _run(monkeypatch, absorb=True)
    assert st["off_rounds"] > 0 and st["probes"] > 0                 # low acceptance first: spec went off
    assert st["catch_n"] > 0 and st["catch_rows"] > 0 and st["catch_ms"] > 0
    assert st["head_rounds"] > 150, st                                # high acceptance: back on for most of the rest


def test_without_the_split_spec_stays_off(monkeypatch):
    _, nohook = _run(monkeypatch, absorb=False)                        # a drafter with no absorb(): the former path
    assert nohook["catch_n"] == 0 and nohook["catch_ms"] == 0
    assert nohook["head_rounds"] < 60, nohook                          # the trap: probes charged the backlog never win


def test_short_queue_is_not_split():
    """the per-round queue (accepted rows of the last round, <= depth + 1) stays in the draft: a steady round's real cost"""
    d = LazyHead(Clock(), Cost(), acc, depth=3)
    d.q = 4
    assert d.absorb() == 0 and d.q == 4


@pytest.mark.parametrize("seed", [0, 1])
def test_mtp_gqa_absorb_gives_bit_identical_drafts(seed):
    """PackMTPDrafter.absorb() makes the split pending() makes inside the draft: the same drafts, round after round"""
    import random
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    from tests.spec.test_mtp_gqa_drafter import CFG, V, hid, weights
    W, depth = weights(seed), 3
    arms = [PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=depth, graph=False) for _ in range(2)]
    rnd = random.Random(seed)
    seq = [rnd.randrange(V) for _ in range(9)]
    for dr in arms:
        dr.reset(seq); dr.state.n_ctx = 0
        dr.feed(torch.cat([hid(seq[j], j) for j in range(len(seq))]))
    seq.append(rnd.randrange(V))
    for dr in arms:
        dr.push(seq[-1:])
    pend, absorbed = [], 0
    for i in range(12):
        cooling = 2 <= i <= 7                                         # 6 off rounds: a backlog > depth + 1
        if not cooling:
            outs = []
            for k, dr in enumerate(arms):
                if pend:
                    dr.feed(torch.cat(pend))
                    if k == 1:
                        absorbed += dr.absorb()
                outs.append(dr.propose(depth))
            pend = []
            assert outs[0] == outs[1], i
        n = 0 if cooling else rnd.randint(0, depth)
        p0 = len(seq) - 1
        em = [rnd.randrange(V) for _ in range(n + 1)]
        rows = torch.cat([hid(seq[p0 + j] if j == 0 else em[j - 1], p0 + j) for j in range(n + 1)])
        if cooling:
            pend.append(rows)
        else:
            for dr in arms:
                dr.feed(rows)
        seq += em
        for dr in arms:
            dr.push(em)
    assert absorbed > 0
    assert arms[0].n_eager_rows == arms[1].n_eager_rows                # the same rows committed eagerly, in the same split


def test_graph_mtp_absorb_bookkeeping():
    """MtpDrafter.absorb(): a long queue commits all pairs but the last at the right positions; propose then pays one row"""
    from kyojin_core.spec.heads.paired_mtp import MtpDrafter
    dr = object.__new__(MtpDrafter)
    calls = []
    dr._mtp_rows = dr._mtp_fill = lambda toks, h, p0: calls.append((list(toks), int(h.shape[0]), p0)) or torch.zeros(int(h.shape[0]), 2)
    dr.depth, dr.ids, dr.mv = 3, list(range(20)), 10
    dr.pend = [torch.zeros(3, 2), torch.zeros(1, 2)]                  # 4 rows = depth + 1: the round's own queue, not split
    assert dr.absorb() == 0 and calls == []
    dr.ids = list(range(17)); dr.pend = [torch.zeros(4, 2), torch.zeros(3, 2)]    # 7 rows for ids 10 .. 16
    assert dr.absorb() == 6
    assert calls == [([10, 11, 12, 13, 14, 15], 6, 10)] and dr.mv == 16 and int(dr._pend_cat().shape[0]) == 1


def test_policy_stats_reach_v1_stats():
    """a solo spec request's SpecController.stats: the last one as /v1/stats spec_policy, its counts summed under timing (n_spec_*, t_spec_catch_s)"""
    import collections
    from kyojin_core.server import App
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.fakes import ByteTok, FakeFamily
    e = object.__new__(BatchGraphEngine)
    e.stats = collections.Counter()
    e.status = lambda: {"waiting": 0, "prefilling": 0, "decoding": 0}
    pol = {"head_rounds": 30, "plain_rounds": 200, "off_rounds": 198, "probes": 5, "catch_n": 5, "catch_rows": 190, "catch_ms": 1140.0,
           "fill_ms": 9.5, "verify_ms": {1: 83.6, 2: 98.1}}
    e._note_spec({"verify_rounds": 30, "policy": pol})
    e._note_spec({"verify_rounds": 0, "policy": {}})                  # a plain / sampled request: no controller, nothing noted
    e._note_spec({"verify_rounds": 3, "policy": dict(pol, catch_n=1, catch_rows=8, catch_ms=48.0)})
    st = App(e, ByteTok(), FakeFamily(), "toy").stats()
    assert st["spec_policy"]["catch_rows"] == 8 and st["spec_policy"]["fill_ms"] == 9.5
    t = st["timing"]
    assert t["n_spec_catch_n"] == 6 and t["n_spec_catch_rows"] == 198 and t["n_spec_off_rounds"] == 396 and t["n_spec_probes"] == 10
    assert abs(t["t_spec_catch_s"] - 1.188) < 1e-9
