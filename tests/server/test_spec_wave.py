# SPDX-License-Identifier: MIT
"""The CPU form of the served multi-user + speculation gate (tools/served_parity_smoke.py section 2b, one wave of 4 concurrent requests with
speculation ON and OFF): the same wave on the CPU toy engine, plus the two batch-engine branches the served wave relies on:
- tests/server/test_spec_wave.py::test_spec_wave_4_users_matches_solo: 4 users on one shared prefix, spec ON and spec OFF (KYOJIN_SPEC), each
  concurrent reply == its solo text, cached_tokens > 0, no error reason
- ::test_step_batch_spec_plain_round_4_lanes: the plain round of _step_batch_spec (gate cooldown) over 4 lanes: one token per lane, stop refused
- ::test_lane_prefill_readahead_path: a lane prefill split in slices passes the next slice as prefill(ahead=) (batch_engine._ahead) and the
  text is the plain greedy one"""
from __future__ import annotations

from kyojin_core.engine.state_iface import SlotHead
import os
import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter, with_taps
from kyojin_core.spec.heads.mtp_head import PackMTPHead# noqa: E402
from tests.graph.test_prefix_snapshot import QCFG, V  # noqa: E402
from tests.server.test_kv_disk_spec import HCFG, _weights  # noqa: E402


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_SPEC", "KYOJIN_PREFILL_BUDGET"):
        monkeypatch.delenv(k, raising=False)


def _engine(head=True, slots=4):
    W = _weights()
    g = with_taps(build(QCFG, None)) if head else build(QCFG, None)
    pool = SessionPool(g, TorchRef(), W, new_state, max_ctx=512, max_sessions=slots + 2, chunk=16)
    if head:
        pool.spec_head = (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), W, HCFG), depth=3, graph=False), ("hn",))
    return BatchGraphEngine(pool, slots=slots, ctx=512, log=lambda *a: None)


def _drain(h, n):
    toks = []
    while True:
        ev = h.events.get(timeout=120)
        if ev[0] == "tok":
            toks.append(ev[1])
        else:
            return toks, ev[1], ev[2]


@pytest.mark.parametrize("spec", ["1", "0"])
def test_spec_wave_4_users_matches_solo(monkeypatch, spec):
    monkeypatch.setenv("KYOJIN_SPEC", spec)
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    ids = torch.randint(1, V, (300,), generator=torch.Generator().manual_seed(21)).tolist()
    qs = [[(k * 7 + 3) % (V - 1) + 1 for _ in range(3 + k)] for k in range(4)]
    prompts = [ids + q for q in qs]
    n = 8
    eng = _engine(slots=4)
    eng.start()
    try:
        _drain(eng.submit(ids, max_new=4, stop_ids=()), 4)              # warm the shared prefix
        solo = [_drain(eng.submit(p, max_new=n, stop_ids=()), n)[0] for p in prompts]
        hs = [eng.submit(p, max_new=n, stop_ids=()) for p in prompts]
        got = [_drain(h, n) for h in hs]
        for k in range(4):
            toks, reason, info = got[k]
            assert reason != "error", info
            assert toks == solo[k], (spec, k, toks, solo[k])
            assert info["cached_tokens"] > 0, (spec, k, info)
    finally:
        eng.stop()


def test_step_batch_spec_plain_round_4_lanes(monkeypatch):
    """_step_batch_spec with the gate in cooldown: the plain round over 4 lanes (one token per lane, stop refused, pos + 1, tap fed)"""
    from kyojin_core.engine.request import Handle, Session
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.batch_engine import BatchGraphEngine, _Slot
    import kyojin_core.backends.cuda.graph_decode as gd_mod
    import kyojin_core.spec.heads.mtp_gqa as mtp_mod
    import kyojin_core.spec.batch_spec as bs_mod
    import kyojin_core.spec.state_iface as si_mod

    N, STOP = 4, 99

    class FakeEx:
        def __init__(self):
            self.be = types.SimpleNamespace(dev="cpu")
            self.state = {"kv0": {"kk": torch.zeros(1, 64, 8), "n": 4}}

    class FakeDr(SlotHead):
        def __init__(self, seq):
            self.m = types.SimpleNamespace(D=8)
            self.depth = 3
            self.ext = 0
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
            self.max_ctx, self.max_sessions = 64, 8
            self.spec_head = (lambda: None, ["hn"])
            self.be = None
            self._last_taps = {}
            self.sess = {i: {"ex": FakeEx(), "pos": 3 + i, "logits": None} for i in range(1, N + 1)}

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

    class FakeBV:                                                       # rows=1 (bp): lane i's next token = 30 + i (lane N-1: its stop id)
        def __init__(self, execs, rows=1, wrap=None, warmups=2, total=None):
            self.execs, self.rows = execs, rows
            self.n_capture = self.n_eager = self.n_replay = 0

        def run(self, vt, p0s):
            M = self.rows
            lg = torch.full((len(self.execs) * M, 128), -10.0)
            for i in range(len(self.execs)):
                for j in range(M):
                    tg = [10, 11, 99, 0][i] if M > 1 else (STOP if i == N - 1 else 30 + i)
                    lg[i * M + j, tg] = 10.0
            self._o = {"hn": torch.ones(len(self.execs) * M, 8)}
            return lg

        def outputs(self):
            return self._o

    class FakeBD:
        def __init__(self, drs, warmups=2):
            self.gf = types.SimpleNamespace(n_capture=0, seen=5, warm=2)

        def run(self, pend):
            return torch.tensor([[10, 11, 12]] * N, dtype=torch.long)

    monkeypatch.setattr(gd_mod, "BatchGraphDecode", FakeBV)
    monkeypatch.setattr(mtp_mod, "BatchMTPDraft", FakeBD)
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **kw: True)
    monkeypatch.setattr(si_mod, "arm_states", lambda *a, **kw: None)
    monkeypatch.setattr(si_mod, "snapshot_states", lambda st, light=False: {"kv0": {"n": st["kv0"]["n"]}})
    monkeypatch.setattr(si_mod, "rewind_states", lambda st, s0, kept, rows=1: True)

    pool = FakePool()
    eng = BatchGraphEngine(pool, ctx=64, slots=N)
    slots = []
    for i in range(N):
        sid = i + 1
        s = Session(sid, [1, 2, 3, 4], 16, Sampling(temperature=0.0), frozenset({STOP}), Handle(eng))
        s.out, s.n_gen = [7 + i], 1
        sl = _Slot(sid, s, None, keep=(i == 0), dr=FakeDr([1, 2, 3, 4, 7 + i]))
        sl.nxt = 7 + i
        slots.append(sl)
        eng.act[sid] = sl
    eng._plain_rt[N] = [3, 0.05]
    gate = eng._bs_gates["adapt"]
    monkeypatch.setattr(gate, "skip", lambda n: False)
    monkeypatch.setattr(gate, "decide", lambda *a: False)               # a plain round that keeps the drafters in step

    assert eng._spec_round(slots) is not None
    assert eng.stats["batch_spec_plain_rounds"] == 1 and eng.stats["batch_spec_rounds"] == 0
    for i, sl in enumerate(slots[:N - 1]):
        tok = 30 + i
        assert sl.s.out == [7 + i, tok] and sl.nxt == tok and pool.sess[sl.sid]["pos"] == 5 + i
        assert sl.dr.pushed == [tok] and sl.dr.fed == [(1, 8)] and eng.act.get(sl.sid) is sl
    last = slots[N - 1]                                                # its token is the stop id: push refuses it, the lane leaves
    assert last.s.out == [7 + N - 1] and last.dr.fed == [] and last.dr.pushed == [] and last.sid not in eng.act


def _run_pool(pool, ids_list, n=6):
    eng = BatchGraphEngine(pool, ctx=512, slots=len(ids_list), log=lambda *a: None)
    eng.start()
    try:
        hs = [eng.submit(ids, max_new=n, stop_ids=()) for ids in ids_list]
        return [_drain(h, n)[0] for h in hs]
    finally:
        eng.stop()


@pytest.mark.parametrize("users", [1, 4])
def test_lane_prefill_readahead_path(monkeypatch, users):
    """a lane prefill longer than the prefill slice hands the next slice to prefill(ahead=) (batch_engine._ahead; the lone prefiller path) and
    the wave's tokens stay the plain greedy ones (the same prompts on a pool without SSD reads)"""
    from tests.server.test_batch_engine import BPool

    class AheadPool(BPool):
        """the toy pool whose sessions read SSD row tables: records the prefill(ahead=) slice of every call"""

        def __init__(self, slots):
            super().__init__(slots)
            self.aheads = []

        def open(self):
            sid = super().open()
            self.sess[sid]["ex"].ssd_row_reads = lambda: True
            return sid

        def prefill(self, sid, ids, on_chunk=None, ahead=None, chunk=None):
            self.aheads.append(None if ahead is None else list(ahead))
            return super().prefill(sid, ids, on_chunk=on_chunk, ahead=ahead, chunk=chunk)

    monkeypatch.setenv("KYOJIN_PREFILL_BUDGET", "8")
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "8")                     # the lone prefiller chunk plan (engine.tick._lone_chunk) reads the chunk, not the budget
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    base = [5 + (i * 7) % 40 for i in range(36)]
    prompts = [base + [(k * 3 + j) % 40 + 1 for j in range(4)] for k in range(users)]
    ref = _run_pool(BPool(users), prompts)
    pool = AheadPool(users)
    got = _run_pool(pool, prompts)
    assert got == ref and all(t for t in got)
    if users == 1:                                                     # the lone prefiller path: the next slice is read ahead
        aheads = [a for a in pool.aheads if a]
        assert aheads and max(len(a) for a in aheads) <= 8, pool.aheads
        fed = [len(p) for p in prompts[0:1]]
        assert len(pool.aheads) >= 2
