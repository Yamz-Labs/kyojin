"""Unit tests for M20A stepped BatchSpec inside BatchGraphEngine."""
from __future__ import annotations

from kyojin_core.engine.state_iface import SlotHead
import types
import pytest

torch = pytest.importorskip("torch")


def test_mtp_gqa_fp16_kv_flag():
    from kyojin_core.spec.heads.mtp_head import PackMTPHead

    class DummyBe:
        dev = "cpu"

    cfg = {
        "rms_norm_eps": 1e-6,
        "head_dim": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 32,
        "hidden_size": 32,
    }
    m = PackMTPHead(DummyBe(), lambda _n: torch.zeros(1), cfg, fp16_kv=True)
    assert m.fp16_kv is True
    m0 = PackMTPHead(DummyBe(), lambda _n: torch.zeros(1), cfg)
    assert m0.fp16_kv is None                                        # no flag: head_kv_packed decides at allocation (one default with the server)
    assert m0.kv_packed("cuda") is False                             # default fp16 (ctx unknown)


def test_graph_spec_prefill_commits_chunk_before_handoff():
    """GraphSpec.prefill must commit the just-prefilled chunk to dr.prefill_chunk BEFORE returning on should_handoff."""
    from kyojin_core.spec.graph_spec import GraphSpec

    committed = []

    class FakeEx:
        def __init__(self):
            self.be = types.SimpleNamespace(dev="cpu", prefill_chunk=4)
            self.state = {}

        def run(self, tokens, pos, head_rows="all"):
            T = int(tokens.numel())
            return {"logits": torch.zeros(T, 16), "hn": torch.ones(T, 8)}

    class FakeDr(SlotHead):
        def prefill_chunk(self, taps, start):
            committed.append((int(start), int(taps.shape[0])))

    gs = GraphSpec(FakeEx(), FakeDr(), ("hn",), depth=3, graph=False)
    tok, taps = gs.prefill([1, 2, 3, 4, 5, 6, 7, 8], should_handoff=lambda: True)
    assert tok is None and taps is None
    assert gs._handoff_pos == 4
    assert committed == [(0, 4)]


def test_batch_graph_engine_step_batch_spec_exact_rewind_and_stop(monkeypatch):
    """Stepped _step_batch_spec accepts multi-token drafts, rewinds rejected/stopped rows with rows=M, and updates pos exactly."""
    from kyojin_core.engine.request import Handle, Session
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.batch_engine import BatchGraphEngine, _Slot
    import kyojin_core.backends.cuda.graph_decode as gd_mod
    import kyojin_core.spec.heads.mtp_gqa as mtp_mod
    import kyojin_core.spec.batch_spec as bs_mod
    import kyojin_core.spec.state_iface as si_mod

    rewinds = []

    class FakeEx:
        def __init__(self):
            self.be = types.SimpleNamespace(dev="cpu")
            self.state = {"kv0": {"kk": torch.zeros(1, 64, 8), "n": 4}}

    class FakeDr(SlotHead):
        def __init__(self, seq):
            self.m = types.SimpleNamespace(D=8)
            self.depth = 3
            self.ext = 0
            self.seq = list(seq)
            self.fed = []
            self.pushed = []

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
            self.max_ctx = 64
            self.max_sessions = 4
            self.spec_head = (lambda: None, ["hn"])
            self._last_taps = {}
            self.be = None
            self.decoder = lambda sid: None
            self.sess = {
                1: {"ex": FakeEx(), "pos": 4, "logits": None},
                2: {"ex": FakeEx(), "pos": 5, "logits": None},
            }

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

    class FakeBV:
        def __init__(self, execs, rows=1, wrap=None, warmups=2, total=None):
            self.execs, self.rows = execs, rows
            self.n_capture = self.n_eager = self.n_replay = 0

        def run(self, vt, p0s):
            N, M = len(self.execs), self.rows
            # Slot 0: drafts [10, 11, 12], target predicts [10, 11, 99, 0] -> accept 2 + bonus 99 (kept=3 < 4 -> rewind to 3)
            # Slot 1: drafts [20, 21, 22], target predicts [20, 99, 22, 23] where 99 is stop -> emit 20, stop at 99 (kept=2 -> rewind to 2)
            lg = torch.full((N * M, 128), -10.0)
            targets = [[10, 11, 99, 0], [20, 99, 22, 23]]
            for i in range(N):
                for j in range(M):
                    lg[i * M + j, targets[i][j]] = 10.0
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
    monkeypatch.setattr(si_mod, "arm_states", lambda *a, **kw: None)
    monkeypatch.setattr(si_mod, "snapshot_states", lambda st, light=False: {"kv0": {"n": st["kv0"]["n"]}})
    monkeypatch.setattr(si_mod, "rewind_states", lambda st, s0, kept, rows=1: (rewinds.append((kept, rows)) or True))

    pool = FakePool()
    eng = BatchGraphEngine(pool, ctx=64, slots=4)
    h0, h1 = Handle(eng), Handle(eng)
    s0 = Session(1, [1, 2, 3, 4], 16, Sampling(temperature=0.0), frozenset({98}), h0)
    s1 = Session(2, [1, 2, 3, 4, 5], 16, Sampling(temperature=0.0), frozenset({99}), h1)
    s0.out = [7]; s0.n_gen = 1
    s1.out = [8]; s1.n_gen = 1
    sl0 = _Slot(1, s0, None, keep=True, dr=FakeDr([1, 2, 3, 4, 7]))
    sl1 = _Slot(2, s1, None, keep=False, dr=FakeDr([1, 2, 3, 4, 5, 8]))
    sl0.nxt, sl1.nxt = 7, 8
    eng.act = {1: sl0, 2: sl1}

    assert eng._can_batch_spec([sl0, sl1])
    assert eng._spec_round([sl0, sl1]) is None and s0.out == [7]    # two lanes start plain
    eng._bs_gates["adapt"].trial = 2                                # a probe of this width is running: the round drafts
    clock, draft = [0.0], FakeBD.run
    eng._clock_now = lambda: clock[0]
    monkeypatch.setattr(FakeBD, "run", lambda self, pend: (clock.__setitem__(0, clock[0] + 0.030), draft(self, pend))[1])
    eng._round_end = ([id(sl0), id(sl1)], -0.020)                   # 20 ms of host work since the last round
    assert eng._spec_round([sl0, sl1]) is not None
    # the host work since the last round and the drafting are part of the price, as they are of a plain round's
    assert abs(eng._bs_gates["adapt"].ad[2]["t_spec"] - 0.050) < 1e-9
    assert abs(eng._bs_len[2, 3].cost.v[4] - 50.0) < 1e-6

    # Slot 0 stays live: accepted [10, 11] + bonus 99 -> s0.out = [7, 10, 11, 99], pos = 4 + 3 = 7
    assert s0.out == [7, 10, 11, 99]
    assert pool.sess[1]["pos"] == 7
    assert sl0.nxt == 99
    assert sl0.dr.fed == [(3, 8)]
    assert sl0.dr.pushed == [10, 11, 99]
    # Slot 1 emitted 20 then stopped on 99: s1.out = [8, 20], left eng.act, pos = 5 + 2 = 7
    assert s1.out == [8, 20]
    assert 2 not in eng.act
    assert rewinds == [(3, 4), (2, 4)]
    assert eng.stats["batch_spec_rounds"] == 1
    assert eng.stats["batch_spec_accepted"] == 3
    # a lone lane that lost to plain rounds is skipped by AdaptGate (same rule for width 1 as for N >= 2)
    eng._bs_gates["adapt"].ad[1] = {"win": False, "probed": True, "t_plain": 0.01}
    assert eng._spec_round([sl0]) is None
    assert eng.stats["batch_spec_rounds"] == 1


def test_batch_graph_engine_plain_round_advances_lanes(monkeypatch):
    """A stepped batch-spec round on the plain path (spec gate cooldown: use_spec False) advances every lane through the engine's Scheduler
    (Tick._advance was the _advance method of the dropped mixin: AttributeError on trunk before the fix), pushes its token and leaves a lane
    whose token is a finish reason."""
    from kyojin_core.engine.request import Handle, Session
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.batch_engine import BatchGraphEngine, _Slot
    import kyojin_core.backends.cuda.graph_decode as gd_mod
    import kyojin_core.spec.heads.mtp_gqa as mtp_mod
    import kyojin_core.spec.batch_spec as bs_mod
    import kyojin_core.spec.state_iface as si_mod

    class FakeEx:
        def __init__(self):
            self.be = types.SimpleNamespace(dev="cpu")
            self.state = {"kv0": {"kk": torch.zeros(1, 64, 8), "n": 4}}

    class FakeDr(SlotHead):
        def __init__(self, seq):
            self.m = types.SimpleNamespace(D=8)
            self.depth = 3
            self.ext = 0
            self.seq = list(seq)
            self.fed = []
            self.pushed = []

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
            self.max_ctx = 64
            self.max_sessions = 4
            self.spec_head = (lambda: None, ["hn"])
            self._last_taps = {}
            self.be = None
            self.decoder = lambda sid: None
            self.sess = {
                1: {"ex": FakeEx(), "pos": 4, "logits": None},
                2: {"ex": FakeEx(), "pos": 5, "logits": None},
            }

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

    class FakeBV:
        def __init__(self, execs, rows=1, wrap=None, warmups=2, total=None):
            self.execs, self.rows = execs, rows
            self.n_capture = self.n_eager = self.n_replay = 0

        def run(self, vt, p0s):
            N, M = len(self.execs), self.rows
            lg = torch.full((N * M, 128), -10.0)
            targets = [30, 99] if M == 1 else [[10, 11, 99, 0], [20, 99, 22, 23]]
            for i in range(N):
                for j in range(M):
                    t = targets[i] if M == 1 else targets[i][j]
                    lg[i * M + j, t] = 10.0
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
    monkeypatch.setattr(si_mod, "arm_states", lambda *a, **kw: None)
    monkeypatch.setattr(si_mod, "snapshot_states", lambda st, light=False: {"kv0": {"n": st["kv0"]["n"]}})
    monkeypatch.setattr(si_mod, "rewind_states", lambda st, s0, kept, rows=1: True)

    pool = FakePool()
    eng = BatchGraphEngine(pool, ctx=64, slots=4)
    h0, h1 = Handle(eng), Handle(eng)
    s0 = Session(1, [1, 2, 3, 4], 16, Sampling(temperature=0.0), frozenset({98}), h0)
    s1 = Session(2, [1, 2, 3, 4, 5], 16, Sampling(temperature=0.0), frozenset({99}), h1)
    s0.out = [7]; s0.n_gen = 1
    s1.out = [8]; s1.n_gen = 1
    sl0 = _Slot(1, s0, None, keep=True, dr=FakeDr([1, 2, 3, 4, 7]))
    sl1 = _Slot(2, s1, None, keep=False, dr=FakeDr([1, 2, 3, 4, 5, 8]))
    sl0.nxt, sl1.nxt = 7, 8
    eng.act = {1: sl0, 2: sl1}
    eng._plain_rt[2] = [3, 0.05]
    gate = eng._bs_gates["adapt"]
    monkeypatch.setattr(gate, "skip", lambda n: False)
    monkeypatch.setattr(gate, "decide", lambda *a: False)               # a plain round that keeps the drafters in step

    assert eng._spec_round([sl0, sl1]) is not None
    assert eng.stats["batch_spec_plain_rounds"] == 1 and eng.stats["batch_spec_rounds"] == 0
    # lane 0: one token pushed, pos += 1, fed with its tap row, still in the engine
    assert s0.out == [7, 30] and sl0.nxt == 30 and pool.sess[1]["pos"] == 5
    assert sl0.dr.pushed == [30] and sl0.dr.fed == [(1, 8)]
    assert eng.act.get(1) is sl0
    # lane 1: its token 99 is the stop id: push refuses it (not emitted, s1.out unchanged), the lane leaves without feeding its head
    assert s1.out == [8] and sl1.dr.fed == [] and sl1.dr.pushed == []
    assert 2 not in eng.act
