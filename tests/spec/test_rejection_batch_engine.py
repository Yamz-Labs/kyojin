"""Rejection-sampled speculation inside BatchGraphEngine (CPU fakes): a sampled slot handed off by the single-session path keeps its drafter, the mixed-prefill
taps guard drops a drafter whose rows have no taps (and the pool never slices another session's taps), and _step_batch_spec verifies greedy and sampled
slots in ONE host sync (no argmax when no slot is greedy)."""
from __future__ import annotations

from kyojin_core.engine.state_iface import SlotHead
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.graph_engine import make_pick  # noqa: E402
from kyojin_core.spec import batch_runner as BR  # noqa: E402


class FakeEx:
    def __init__(self):
        self.be = types.SimpleNamespace(dev="cpu")
        self.state = {"kv0": {"kk": torch.zeros(1, 64, 8), "n": 4}}


class FakeDr(SlotHead):
    def __init__(self, seq):
        self.m = types.SimpleNamespace(D=8)
        self.depth, self.ext = 3, 5
        self.seq, self.fed, self.pushed = list(seq), [], []

    def pending(self):
        return ([self.seq[-1]], torch.ones(1, 8), len(self.seq) - 1)

    def feed(self, h):
        self.fed.append(tuple(h.shape))

    def push(self, toks):
        self.pushed.extend(toks)
        self.seq.extend(toks)


class FakePool:
    def __init__(self):
        self.g = types.SimpleNamespace(config={})
        self.max_ctx, self.max_sessions = 64, 4
        self.spec_head = (lambda: None, ["hn"])
        self._last_taps = {}
        self.be = None
        self.sess = {1: {"ex": FakeEx(), "pos": 4, "logits": None}, 2: {"ex": FakeEx(), "pos": 5, "logits": None}}

    def open(self):
        return 1

    def close(self, sid):
        self.sess.pop(sid, None)

    def _graph_ok(self):
        return True

    def _batch_spec_ok(self):
        return True

    @staticmethod
    def _batch_spec_maxn():
        return 8


def _engine(monkeypatch):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    import kyojin_core.spec.state_iface as si_mod
    monkeypatch.setattr(si_mod, "arm_states", lambda *a, **kw: None)
    monkeypatch.setenv("KYOJIN_PC_KEEP", "0")
    pool = FakePool()
    return BatchGraphEngine(pool, ctx=64, slots=4), pool


def _session(eng, sid, ids, sp, stop=frozenset()):
    from kyojin_core.engine.request import Handle, Session
    return Session(sid, list(ids), 16, sp, frozenset(stop), Handle(eng))


def test_mixed_prefill_taps_guard(monkeypatch):
    """SessionPool.step_mixed: taps of the head rows only are never sliced per session; BatchGraphEngine drops a drafter without taps for its slice"""
    from kyojin_core.graph import sessions as S
    pool = S.SessionPool.__new__(S.SessionPool)
    Ex = type("Ex", (), {})                                            # as an Executor: takes a weak reference
    pool.sess = {i: {"pos": 0, "ex": Ex()} for i in (1, 2)}
    pool._last_taps = {1: "stale"}
    pool.max_ctx, pool.dev, pool.spec_head = 64, "cpu", (None, ["hn"])
    pool.be = None                                                     # SessionPool.__init__ sets be (step_mixed releases its prefill scratch)
    pool._check_rows = lambda *a: None
    import kyojin_core.graph.batch as B
    monkeypatch.setattr(B, "run_batch", lambda execs, seg_lens, head_idx, tokens, pos, **kw: {"logits": torch.zeros(len(head_idx), 5), "hn": torch.ones(len(head_idx), 8)})
    pool.step_mixed([(1, [1, 2, 3], False), (2, [4], True)])           # 4 rows, taps for the 1 head row only
    assert pool._last_taps == {}
    monkeypatch.setattr(B, "run_batch", lambda execs, seg_lens, head_idx, tokens, pos, **kw: {"logits": torch.zeros(len(head_idx), 5), "hn": torch.arange(4.0)[:, None].expand(4, 8)})
    pool.step_mixed([(1, [1, 2, 3], False), (2, [4], True)])           # every row has taps: per-session slices
    assert pool._last_taps[1].shape[0] == 3 and float(pool._last_taps[2][0, 0]) == 3.0

    eng, fp = _engine(monkeypatch)
    from kyojin_core.server.batch_engine import _Slot
    sls = []
    for sid in (1, 2):                                                 # two prompts prefilling together: the mixed step
        s = _session(eng, sid, list(range(10, 50)), Sampling(temperature=0.7, seed=sid))
        sl = _Slot(sid, s, make_pick(s.sampling), dr=FakeDr([1]))
        fp.sess[sid]["dr"] = sl.dr
        sls.append(sl)
    eng.act = {sl.sid: sl for sl in sls}
    fp.reserve = lambda *a: None
    fp.step_mixed = lambda items: {}                                   # no taps at all for the slices
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 16)
    monkeypatch.setenv("KYOJIN_PREFILL_BUDGET", "16")
    eng._tick()
    fed = [sl for sl in sls if sl.off > 0]
    assert fed and all(sl.dr is None and "dr" not in fp.sess[sl.sid] for sl in fed)            # a slice without taps: plain decode for that slot
    assert eng.stats["drafter_dropped_taps"] == len(fed)                                       # ... counted in /v1/stats
    assert all(sl.dr is not None for sl in sls if sl.off == 0)                                # a slot that got no rows this tick keeps its drafter


def _batch_spec_round(monkeypatch, picks):
    """two slots, drafts [10, 11, 12] / [20, 21, 22]; target rows put (almost) all mass on [10, 11, 99, 0] / [20, 21, 22, 23]"""
    from kyojin_core.server.batch_engine import _Slot
    import kyojin_core.backends.cuda.graph_decode as gd_mod
    import kyojin_core.spec.heads.mtp_gqa as mtp_mod
    import kyojin_core.spec.batch_spec as bs_mod
    import kyojin_core.spec.state_iface as si_mod
    eng, pool = _engine(monkeypatch)

    class FakeBV:
        def __init__(self, execs, rows=1, wrap=None, warmups=2, total=None):
            self.execs, self.rows = execs, rows
            self.n_capture = self.n_eager = 0

        def run(self, vt, p0s):
            N, M = len(self.execs), self.rows
            lg = torch.full((N * M, 128), -40.0)
            for i, tg in enumerate([[10, 11, 99, 0], [20, 21, 22, 23]]):
                for j in range(M):
                    lg[i * M + j, tg[j]] = 40.0
            self._o = {"hn": torch.ones(N * M, 8)}
            return lg

        def outputs(self):
            return self._o

    class FakeBD:
        def __init__(self, drs, warmups=2):
            self.gf = types.SimpleNamespace(n_capture=0, seen=5, warm=2)

        def run(self, pend):
            return torch.tensor([[10, 11, 12], [20, 21, 22]], dtype=torch.long)

    monkeypatch.setattr(gd_mod, "BatchGraphDecode", FakeBV)
    monkeypatch.setattr(mtp_mod, "BatchMTPDraft", FakeBD)
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **kw: True)
    monkeypatch.setattr(si_mod, "snapshot_states", lambda st, light=False: {})
    monkeypatch.setattr(si_mod, "rewind_states", lambda st, s0, kept, rows=1: True)
    s0 = _session(eng, 1, [1, 2, 3, 4], Sampling(temperature=0.0) if picks[0] is None else picks[0].sp)
    s1 = _session(eng, 2, [1, 2, 3, 4, 5], Sampling(temperature=0.0) if picks[1] is None else picks[1].sp)
    s0.out, s0.n_gen, s1.out, s1.n_gen = [7], 1, [8], 1
    sl0 = _Slot(1, s0, picks[0], keep=True, dr=FakeDr([1, 2, 3, 4, 7]))
    sl1 = _Slot(2, s1, picks[1], keep=True, dr=FakeDr([1, 2, 3, 4, 5, 8]))
    sl0.nxt, sl1.nxt = 7, 8
    eng.act = {1: sl0, 2: sl1}
    syncs = []
    real = torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: (syncs.append(tuple(self.shape)), real(self))[1])
    argmaxes = []
    real_am = BR.token_argmax
    monkeypatch.setattr(BR, "token_argmax", lambda *a, **k: (argmaxes.append(1), real_am(*a, **k))[1])      # the greedy rows' argmax, not a draw's
    assert eng._can_batch_spec([sl0, sl1])
    eng._bs_gates["adapt"].trial = eng._bs_gates["adapt_sampled"].trial = 2     # a probe of this width is running: the round drafts
    assert eng._spec_round([sl0, sl1], False) is not None
    return s0, s1, syncs, argmaxes


def test_batch_spec_greedy_and_sampled_slots_in_one_sync(monkeypatch):
    s0, s1, syncs, argmaxes = _batch_spec_round(monkeypatch, [None, make_pick(Sampling(temperature=1.0, seed=3))])
    assert s0.out == [7, 10, 11, 99]                                   # greedy: 2 accepted + the target's 99
    assert s1.out == [8, 20, 21, 22, 23]                               # sampled, p(draft) ~ 1: all 3 accepted + the bonus
    assert len(syncs) == 1 and argmaxes


def test_batch_spec_all_sampled_no_argmax(monkeypatch):
    picks = [make_pick(Sampling(temperature=0.7, seed=4)), make_pick(Sampling(temperature=1.0, top_p=0.9, seed=5))]
    s0, s1, syncs, argmaxes = _batch_spec_round(monkeypatch, picks)
    assert s0.out == [7, 10, 11, 99] and s1.out == [8, 20, 21, 22, 23]
    assert len(syncs) == 1 and not argmaxes
