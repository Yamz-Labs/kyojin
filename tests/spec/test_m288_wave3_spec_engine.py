# SPDX-License-Identifier: MIT
"""Unit tests for Wave 3 (m288) generic multi-user spec, drafters, HeadArena, KvDisk, and admission fixes."""
from __future__ import annotations

import collections
import types
from types import SimpleNamespace as NS

import pytest

from kyojin_core.spec.policy import BreakEvenGate


# ------------------------------------------------------------------ 1. BreakEvenGate (greedy key) + MlxLaneStore
def test_breakeven_gate_keys_by_width_and_greedy():
    g = BreakEvenGate()
    for _ in range(10):
        g.observe(4, False, 4, 0, 0.020, True, greedy=True)
        g.observe(4, True, 4, 12, 0.060, True, greedy=True)
    assert g.be(4, greedy=True).state == "off"
    assert g.be(4, greedy=False).state == "on"                        # sampled verdict unaffected by greedy loss
    assert g.plain_left(4, greedy=True) > 0
    assert g.plain_left(4, greedy=False) == 0
    # Seed inheritance stays within same greedy flag
    assert g.be(6, greedy=True).state == "off"
    assert g.be(6, greedy=False).state == "on"
    # Backward compat: plain integer keys still refer to greedy
    assert g.be(4) is g.be(4, greedy=True)
    assert 4 in g.store and (4, False) in g.store


def test_mlx_lane_store_marks_uncompiled_verify_unsteady_and_separates_sampled():
    from kyojin_core.backends.lane_store_mlx import MlxLaneStore

    class _Rounds:
        def __init__(self):
            self._VSEEN = {}
            self._VNO = set()
            self._VPROGS = {}
            self.STAT = {"traces": 0, "vtraces": 0}

    class _Ver:
        def __init__(self, rounds, mode):
            self.rounds, self.mode = rounds, mode
            self.lanes, self.greedy = [], True

        def spec_verify_bc(self, bc, toks):
            if self.mode == "warm":
                self.rounds._VSEEN["k"] = self.rounds._VSEEN.get("k", 0) + 1
            elif self.mode == "compile_pop":
                self.rounds._VSEEN.pop("k", None)
            elif self.mode == "vtrace":
                self.rounds.STAT["vtraces"] = self.rounds.STAT.get("vtraces", 0) + 1
            elif self.mode == "vprog":
                self.rounds._VPROGS["k"] = object()
            elif self.mode == "trace":
                self.rounds.STAT["traces"] += 1
            elif self.mode == "fail":
                self.rounds._VNO.add("k")
            return NS(argmax=[[0] * len(t) for t in toks], commit=lambda acc: None)

    class _Dr:
        def __init__(self):
            self.depth = 3

        def push(self, toks):
            pass

        def propose(self, n):
            return [1] * n

    def _run(mode, pk):
        rounds = _Rounds()
        if mode == "compile_pop":
            rounds._VSEEN["k"] = 8
        ver = _Ver(rounds, mode)
        gate = BreakEvenGate()
        seen = {}
        orig_obs = gate.observe

        def spy_obs(*a, **kw):
            seen["args"], seen["kw"] = a, kw
            return orig_obs(*a, **kw)

        gate.observe = spy_obs
        class _Req:
            def __init__(self):
                self.max_new = 50
                self.n_gen = 0

        eng = NS(stats={}, _batch_gates={"be": gate})
        ln0 = NS(dr=_Dr(), cp=None, pk=pk, nxt=1, sp=[0, 0, 0], st=NS(_spec_cfg=None), s=_Req(), dr_gap0=None, fed=[1])
        ln1 = NS(dr=_Dr(), cp=None, pk=pk, nxt=2, sp=[0, 0, 0], st=NS(_spec_cfg=None), s=_Req(), dr_gap0=None, fed=[2])
        wave = NS(
            engine=eng, spec=True, depth=3, win=16, _pipe=None, BD=NS(ROUNDS=rounds),
            lane_ver=ver, _tight_ram=lambda: False, _round_from=lambda d: 0.0, _push_tok=lambda ln, t: False,
        )
        store = MlxLaneStore(wave)
        plan = store.spec_plan([ln0, ln1])
        assert plan is not None
        ver.spec_verify_bc(None, [[1, 1], [2, 1]])
        fin = plan["fin_kw"]()
        return fin, gate

    fin_warm, g_warm = _run("warm", None)
    assert fin_warm["steady"] is False and fin_warm["greedy"] is True
    assert 2 in g_warm.store and (2, False) not in g_warm.store

    fin_trace, _ = _run("trace", None)
    assert fin_trace["steady"] is False

    fin_fail, _ = _run("fail", None)
    assert fin_fail["steady"] is False

    fin_pop, _ = _run("compile_pop", None)
    assert fin_pop["steady"] is False

    fin_vtrace, _ = _run("vtrace", None)
    assert fin_vtrace["steady"] is False

    fin_vprog, _ = _run("vprog", None)
    assert fin_vprog["steady"] is False

    fin_ok, g_samp = _run("compiled", object())
    assert fin_ok["steady"] is True and fin_ok["greedy"] is False
    assert (2, False) in g_samp.store and 2 not in g_samp.store

    # plain_ran preserves saved _gkw even if ln.pk was cleared before plain_ran runs
    store = MlxLaneStore(NS(engine=NS(stats={}), _batch_gates={}))
    g_keep = BreakEvenGate()
    store._gate, store._run, store._gkw, store._ref = g_keep, 1, {"greedy": False}, True
    store.plain_ran([NS(pk=None)], 20.0)
    assert (1, False) in g_keep.store and 1 not in g_keep.store


# ------------------------------------------------------------------ 3. BatchGraphEngine (_admit_flush / _vram_admits) + KvDisk
def test_admit_flush_gates_gc_and_cache_growth(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE

    calls = []
    cached = [100 << 20]
    monkeypatch.setattr(BE.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(BE._vram, "cached_bytes", lambda: cached[0])

    eng = object.__new__(BE.BatchGraphEngine)
    eng._dead_gen = 2
    eng._reclaimed_gen = 2
    eng._reclaimed_cached = 100 << 20
    eng._empty_cache = lambda: calls.append("empty")

    # No growth, no dead objects -> no gc, no empty_cache
    eng._admit_flush()
    assert calls == []

    # Cache grew (even < 64 MiB), no dead objects -> empty_cache only, NO gc (preserves admit_ladder flushed=True contract)
    cached[0] = (100 << 20) + 1024
    eng._admit_flush()
    assert calls == ["empty"]

    # Shrink updates watermark without flushing
    calls.clear()
    cached[0] = 90 << 20
    eng._admit_flush()
    assert calls == [] and eng._reclaimed_cached == 90 << 20

    # Dead object appeared -> full _reclaim_dead (gc + empty_cache)
    calls.clear()
    eng._dead_gen = 3
    eng._admit_flush()
    assert calls == ["gc", "empty"]
    assert eng._reclaimed_gen == 3


def test_passes_in_a_row_flush_once_when_the_cache_cannot_be_given_back(monkeypatch):
    """a pass the card would cut: the allocator cache is emptied only when what grew since the last flush could cover what is missing"""
    pytest.importorskip("torch")
    from types import SimpleNamespace as NS

    from kyojin_core.server import batch_engine as BE

    calls, free, cached = [], [1 << 30], [1100 << 20]                  # 1.1 GiB of cache the allocator keeps whatever is asked
    monkeypatch.setattr(BE._vram, "cached_bytes", lambda: cached[0])
    monkeypatch.setattr(BE._vram, "_rt", lambda: NS(mem_info=lambda: (free[0], 24 << 30)))
    eng = object.__new__(BE.BatchGraphEngine)
    eng._dead_gen = eng._reclaimed_gen = 2
    eng._empty_cache = lambda: calls.append("empty")
    cap = lambda: BE._vram.vram_row_cap(2000, 4, 1 << 20, margin_bytes=0, flush=eng._admit_flush)    # short by ~980 MiB

    cap()
    cached[0] += 64 << 20                                              # a pass later: a little more, far under what is missing
    cap()
    assert calls == ["empty"]
    cached[0] += 1 << 30                                               # something was freed: it can hold the shortfall
    cap()
    assert calls == ["empty", "empty"]


def test_vram_admits_memoizes_ram_ranked_once(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE
    from kyojin_core.engine import kv_budget

    calls = {"ranked": 0, "peek": 0}
    seen_ops = {}

    def fake_admit_bytes(*a, ops=None, **kw):
        seen_ops["spare1"] = ops.spare()
        seen_ops["in_place"] = ops.in_place()
        seen_ops["held_kv"] = ops.held_kv()
        seen_ops["spare2"] = ops.spare()
        return True

    monkeypatch.setattr(kv_budget, "admit_bytes", fake_admit_bytes)
    monkeypatch.setattr(kv_budget, "admit_unmeasured", lambda *a, **kw: None)
    monkeypatch.setattr(BE, "_rt", lambda: NS(accel=lambda: True, mem_info=lambda: (16 << 30, 24 << 30)))

    prefix = list(range(300))
    eng = object.__new__(BE.BatchGraphEngine)
    eng.pool = NS(
        dev="cpu", max_sessions=4, spec_head=None, be=None,
        sess={1: {"pos": len(prefix), "ex": NS(state={})}},
    )
    eng._oom_hold = 0
    eng.nslots = 4
    eng.ctx = 4096
    eng.act = {}
    eng.q = []
    eng.cur = None
    eng.sid = None
    eng.stats = {}
    eng._kv_per, eng._kv_fixed, eng._dr_kv_per = 1.0, 0.0, 0.0
    eng._kv_win = (0.0, 0)
    eng._row_bytes, eng._step_base, eng._oom_extra = 0.0, 0.0, 0
    eng._no_evict = False
    eng._mark_cost = (0, {})
    eng._admit_horizon = lambda: 512
    eng._host_mem_info = lambda: None
    eng._held = lambda sid: ((4, 1, 0), (0, 0), (0, 0, 0), 0, (0, 0, 0))
    eng._droppable_spec_graphs = lambda s: False
    eng.prefix_disk_ok = lambda: True

    def ranked(ids, least):
        calls["ranked"] += 1
        return [(len(prefix), (1, prefix))]

    def peek(ids, above=0):
        calls["peek"] += 1
        return 0

    eng.prefix = NS(ranked=ranked, resident=[(1, prefix)])
    eng.park = NS(peek=peek)
    eng.disk = None
    s = NS(ids=prefix + [999], max_new=16)
    assert eng._vram_admits(s) is True
    assert calls == {"ranked": 1, "peek": 1}
    assert seen_ops["spare1"] == [1] and seen_ops["spare2"] == [1]
    assert seen_ops["in_place"] and seen_ops["held_kv"] == (4, 0)          # 4 bytes a row, 1 row held, no fixed state


def test_vram_admits_does_not_credit_short_shared_prefix(monkeypatch):
    """a 5000-token prompt sharing only 300 tokens with a kept chat will not continue that chat in place (solo_need wants half), so admission must
    bill it in full and make room instead of crediting the kept chat's KV"""
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE
    from kyojin_core.engine import kv_budget

    row = 1 << 20
    shared = list(range(300))
    kept_toks = shared + [1000 + i for i in range(4700)]
    new_toks = shared + [9000 + i for i in range(4700)]
    free = [3000 * row + (4 << 30)]                                        # enough after evicting kept, far under 5000 MiB + 4 GiB
    evicted = []

    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free[0], 128 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a: None, raising=False)
    monkeypatch.setattr(kv_budget, "admit_unmeasured", lambda *a, **kw: None)
    monkeypatch.setattr(BE, "_rt", lambda: NS(accel=lambda: True, mem_info=lambda: (free[0], 128 << 30), empty_cache=lambda: None))

    eng = object.__new__(BE.BatchGraphEngine)
    eng.pool = NS(dev="cpu", max_sessions=4, spec_head=None, be=None, sess={1: {"pos": len(kept_toks), "ex": NS(state={})}})
    eng._oom_hold = 0
    eng.nslots = 4
    eng.ctx = 16384
    eng.act = {}
    eng.q = []
    eng.cur = None
    eng.sid = None
    eng.stats = {}
    eng._kv_per, eng._kv_fixed, eng._dr_kv_per = float(row), 0.0, 0.0
    eng._kv_win = (0.0, 0)
    eng._row_bytes, eng._step_base, eng._oom_extra = 0.0, 0.0, 0
    eng._no_evict = False
    eng._mark_cost = (0, {})
    eng._admit_horizon = lambda: 16
    eng._host_mem_info = lambda: (free[0], 128 << 30)
    monkeypatch.setattr(eng, "_unified", lambda: True)
    eng._held = lambda sid: ((row, len(kept_toks), 0), (0, 0), (0, 0, 0), 0, (0, 0, 0))
    eng._droppable_spec_graphs = lambda s: False
    eng.prefix_disk_ok = lambda: True
    eng.prefix = NS(ranked=lambda ids, least: [(len(shared), (1, kept_toks))], resident=[(1, kept_toks)])
    eng.park = NS(peek=lambda ids, above=0: 0)
    eng.disk = None

    def evict_one(spare=()):
        if not eng.prefix.resident or eng.prefix.resident[0][0] in spare:
            return False
        sid = eng.prefix.resident.pop(0)[0]
        evicted.append(sid)
        free[0] += len(kept_toks) * row
        return True

    def drop_kept():
        while eng.prefix.resident:
            sid = eng.prefix.resident.pop(0)[0]
            evicted.append(sid)
            free[0] += len(kept_toks) * row

    eng._evict_victim = evict_one
    eng._drop_kept = drop_kept
    eng._admit_flush = lambda: None
    eng._mark_dead = lambda: None
    eng._held_bytes = lambda sid: len(kept_toks) * row
    s = NS(ids=new_toks, max_new=16)
    assert eng._vram_admits(s) is True
    assert evicted == [1]                                                  # kept chat was NOT credited and was evicted first


def test_kv_disk_peek_cache_and_index_gen(tmp_path, monkeypatch):
    from kyojin_core.engine import kv_disk as KD

    kd = KD.KvDisk(str(tmp_path), {"id": "ns"}, cap_bytes=0, writer=False)
    assert kd._index_gen == 0
    ids = [1, 2, 3, 4, 5, 6, 7, 8]
    dg = KD.digest(ids, 4).hex()
    fake_path = str(tmp_path / "a.kvpage")
    kd._add(fake_path, {"n": 4, "digest": dg, "deps": []}, {"pdeadbeef": {"data_offsets": [0, 8]}}, 0, 8)
    assert kd._index_gen == 1

    calls = [0]
    orig_pd = KD.prefix_digests

    def spy_pd(x, lens):
        calls[0] += 1
        return orig_pd(x, lens)

    monkeypatch.setattr(KD, "prefix_digests", spy_pd)
    assert kd.peek(ids) == 4
    assert kd.peek(ids) == 4                                          # cached hit
    assert calls[0] == 1

    # _drop_path invalidates cache and bumps _index_gen
    kd._drop_path(fake_path)
    assert kd._index_gen == 2
    assert len(kd._peek_cache) == 0
    assert kd.peek(ids) == 0

    # clear() bumps _index_gen and clears cache
    kd._add(fake_path, {"n": 4, "digest": dg, "deps": []}, {"pdeadbeef": {"data_offsets": [0, 8]}}, 0, 8)
    assert kd.peek(ids) == 4
    gen_before = kd._index_gen
    kd.clear()
    assert kd._index_gen > gen_before and len(kd._peek_cache) == 0

    # LRU bound check (<= 256)
    kd._add(fake_path, {"n": 4, "digest": dg, "deps": []}, {"pdeadbeef": {"data_offsets": [0, 8]}}, 0, 8)
    for i in range(300):
        kd.peek([i, i + 1, i + 2, i + 3, i + 4])
    assert len(kd._peek_cache) <= 256


# ------------------------------------------------------------------ 4. HeadArena + BatchMTPDraft
def test_head_arena_default_margin_fits_tight_vram(monkeypatch):
    from kyojin_core.spec.heads.mtp_gqa import HeadArena

    monkeypatch.delenv("KYOJIN_ARENA_MARGIN_GIB", raising=False)
    ha = object.__new__(HeadArena)
    # the default margin is the row margin, not the arena's context ladder: free=1.72 GiB passes
    ok = ha._init_budget(nslots=2, nkv=1, hd=256, margin_gib=None, free_bytes=int(1.72 * 2 ** 30), dev="cpu")
    assert ok is True and ha.why is None


def test_batch_mtp_draft_zeros_only_pad_slice_and_subset_graph(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.spec.heads import paired_mtp as PM

    class _ZeroSpyTensor:
        def __init__(self, t):
            self.t = t
            self.zero_calls = []

        @property
        def shape(self):
            return self.t.shape

        @property
        def dtype(self):
            return self.t.dtype

        def zero_(self):
            self.zero_calls.append("all")
            self.t.zero_()

        def __getitem__(self, sl):
            if isinstance(sl, slice) and sl.start is not None:
                sub = self.t[sl]
                spy = self

                class _Slice:
                    def zero_(self):
                        spy.zero_calls.append(("slice", sl.start, sl.stop))
                        sub.zero_()

                    def copy_(self, x):
                        sub.copy_(x)

                return _Slice()
            return self.t[sl]

    # 1. Verify _load zeros only b.h[n*R:] on arena path
    bd = object.__new__(PM.BatchMTPDraft)
    bd.OPS, bd.N, bd.R, bd.depth, bd.appends, bd.contig, bd.dev = "torch", 4, 2, 2, False, False, "cpu"
    bd.ha = NS(dummy=3)
    bd.ctx_b = 1024
    raw_h = torch.arange(4 * 2 * 4, dtype=torch.float32).reshape(8, 4)
    spy_h = _ZeroSpyTensor(raw_h)
    bd.b = NS(h=spy_h, tok=torch.zeros(8, dtype=torch.long), pos=torch.zeros(8, dtype=torch.long),
              posc=torch.zeros(4, dtype=torch.long), extra=torch.zeros(4, dtype=torch.long))
    monkeypatch.setattr(PM, "load_ids", lambda *a, **kw: None)
    orig_ops = PM.get_ops

    class _OpsWrap:
        def __getattr__(self, name):
            return getattr(orig_ops("torch"), name)

        def cat_into(self, hs, dst):
            pass

    monkeypatch.setattr(PM, "get_ops", lambda k: _OpsWrap())
    pend = [([1, 2], torch.ones((2, 4)), 0), ([3, 4], torch.ones((2, 4)), 0)]
    bd._load(pend, slots=[0, 1])
    assert spy_h.zero_calls == [("slice", 4, None)]

    # 2. Verify subset _sub[key] enables graph=self.graph, propagates took, and bounds cache to MAX_SUB (LRU)
    monkeypatch.setattr(PM, "get_ops", orig_ops)
    created = []
    took_seen = []

    class _SubStub:
        def __init__(self, drs, graph=None, warmups=2, depth=None, conf=False):
            self.gf = object()
            self.took = None
            created.append((len(drs), graph, warmups))

        def run(self, pend):
            if self.took is not None:
                self.took(self.gf)
            return "sub_out"

    orig_cls = PM.BatchMTPDraft
    monkeypatch.setattr(PM, "BatchMTPDraft", _SubStub)
    drs = [NS(_batch_refusal=lambda: None, reserve_rows=lambda n: None, _kv_packed=lambda: False) for _ in range(12)]
    parent = object.__new__(orig_cls)
    parent.OPS, parent.all_drs, parent.drs, parent._live_idx, parent._sub = "torch", drs, drs, list(range(12)), {}
    parent.graph, parent.warmups, parent.depth, parent.conf, parent.graphs = True, 1, 2, False, {}
    parent.took = lambda gf: took_seen.append(gf)
    assert parent.run([([1], torch.ones((1, 4)), 0)], drs=[0]) == "sub_out"
    assert created == [(1, True, 1)] and len(took_seen) == 1
    drs[1]._batch_refusal = lambda: "no graph"
    assert parent.run([([1], torch.ones((1, 4)), 0)], drs=[1]) == "sub_out"
    assert created[-1] == (1, False, 1) and len(took_seen) == 2
    for i in range(2, 12):
        assert parent.run([([1], torch.ones((1, 4)), 0)], drs=[i]) == "sub_out"
    assert len(parent._sub) == orig_cls.MAX_SUB
    assert (0,) not in parent._sub and (11,) in parent._sub

    # Verify real BatchMTPDraft.run invokes self.took(self.gf) before self.gf.run()
    real_took = []
    real_bd = object.__new__(orig_cls)
    real_bd.OPS, real_bd.all_drs, real_bd.drs, real_bd._live_idx, real_bd._sub = "torch", [drs[0]], [drs[0]], [0], {}
    real_bd.graph, real_bd.warmups, real_bd.depth, real_bd.conf, real_bd.ha, real_bd.appends, real_bd.contig = True, 1, 2, False, None, False, False
    real_bd._load = lambda *a, **kw: None
    real_bd.gf = NS(run=lambda: (real_took.append("run") or "ok"))
    real_bd.took = lambda gf: real_took.append(("took", gf))
    assert real_bd.run([([1], torch.ones((1, 4)), 0)]) == "ok"
    assert real_took == [("took", real_bd.gf), "run"]


# ------------------------------------------------------------------ 5. SharedKvHead cut_rows + BlockHead draft_conf_many batching
def test_shared_kv_ensure_qhead_applies_cut_rows_and_slices_lc_out(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import caps
    from kyojin_core.spec.heads.draft_vocab import cut_rows
    from kyojin_core.spec.heads.shared_kv import SharedKvHead

    V, D, R = 262144, 64, 4
    want_n = cut_rows(V)
    assert want_n == 131072
    seen = {}

    class _Be:
        def draft_head_q8(self, w, vocab, bits=4):
            seen["q8"] = (tuple(w.shape), vocab, bits)
            return ("q_full", vocab)

        def draft_head_rows(self, qh, n):
            seen["cut"] = (qh, n)
            return ("q_cut", n)

        def draft_head_logits(self, x, qh):
            seen["logits"] = qh
            return torch.zeros((x.shape[0], qh[1]), dtype=torch.float32)

    monkeypatch.setattr(caps, "on_accel", lambda x: True)
    monkeypatch.setattr(caps, "alloc_free_bytes", lambda dev: 1 << 40)

    head = object.__new__(SharedKvHead)
    head.OPS, head._dt, head.be, head.eps = "torch", "float16", _Be(), 1e-5
    head.lm = torch.zeros((V, D), dtype=torch.float16)
    head.tail = {
        "lc.hidden_norm.weight": torch.ones(D, dtype=torch.float16),
        "lc.embed_norm.weight": torch.ones(D, dtype=torch.float16),
        "lc.gate.weight": torch.zeros((8, 2 * D), dtype=torch.float16),
        "lc.up.weight": torch.zeros((8, 2 * D), dtype=torch.float16),
        "lc.down.weight": torch.zeros((R, 8), dtype=torch.float16),
        "lc.out.weight": torch.zeros((V, R), dtype=torch.float16),
        "lc.slot_scale": torch.ones(2, dtype=torch.float16),
        "conf.weight": torch.zeros((1, D + R), dtype=torch.float16),
        "conf.bias": torch.zeros(1, dtype=torch.float16),
    }
    head.emb = torch.zeros((V, D), dtype=torch.float16)
    head._nw = {}
    head._qhead = None
    head._dvocab = V
    head._lc_out = None

    from kyojin_core.graph.ops import get_ops
    o = get_ops("torch")
    qh = head._ensure_qhead(o)
    assert qh == ("q_cut", want_n)
    assert head._dvocab == want_n
    assert head._lc_out is not None and head._lc_out.shape == (want_n, R)
    out_t, out_c = head._tail_conf(o, torch.zeros((2, 2, D), dtype=torch.float16), torch.zeros(2, dtype=torch.long), 2, 2)
    assert out_t.shape == (2, 2) and out_c.shape == (2, 2)
    assert seen["logits"] == ("q_cut", want_n)


def test_block_head_draft_conf_many_batches_eval_and_matches_scalar(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.spec.heads import block_head as BH

    D, V, B = 4, 8, 3

    class _FakeDr:
        def __init__(self):
            self.g = NS(outputs=("logits", "hn"), states={})
            self.state = None

        def run(self, tokens, pos, head_rows):
            tag = int(self.state["tag"]["v"])
            base = torch.arange(head_rows * V, dtype=torch.float32).reshape(head_rows, V) + tag * 0.1
            # Vary argmax deterministically by tag and position
            for k in range(head_rows):
                base[k, (tag + k + int(tokens[0])) % V] += 100.0
            hn = torch.full((head_rows, D), float(tag + 1), dtype=torch.float32)
            return {"logits": base, "hn": hn}

    def _new_st(tag):
        return BH.BlockState(states={"tag": {"v": tag}}, n_ctx=5)

    head = BH.BlockHead(
        NS(g=NS(states={}), be=None), _FakeDr(), lambda k, sp: {},
        torch.zeros((2, V)), torch.zeros((V, 2)),
        block=B, noise_id=0, device="cpu", window=0, kind="torch",
        conf_w=torch.ones((1, D + 2)), conf_threshold=0.0,
    )
    head._capt = False

    sts_ref = [_new_st(i) for i in range(3)]
    ref_t, ref_p = [], []
    for i, st in enumerate(sts_ref):
        t, p = head.draft_conf(st, anchor=i + 1, pos=5, depth=3)
        ref_t.append(t)
        ref_p.append(p)

    # Spy on o.eval inside draft_conf_many: expect exactly 1 call for 3 live slots
    eval_calls = [0]
    orig_get_ops = BH.get_ops

    class _SpyOps:
        def __getattr__(self, name):
            return getattr(orig_get_ops("torch"), name)

        def eval(self, *a):
            eval_calls[0] += 1
            return orig_get_ops("torch").eval(*a)

    monkeypatch.setattr(BH, "get_ops", lambda k: _SpyOps())
    sts_many = [_new_st(0), _new_st(1), _new_st(2)]
    sts_many[1].n_ctx = 99                                            # out of sync -> skipped cleanly
    got_t, got_p = head.draft_conf_many(sts_many, [1, 2, 3], [5, 5, 5], depth=3)
    assert eval_calls[0] == 1
    assert got_t[0] == ref_t[0] and got_p[0] == pytest.approx(ref_p[0])
    assert got_t[1] == [] and got_p[1] == []
    assert got_t[2] == ref_t[2] and got_p[2] == pytest.approx(ref_p[2])
    assert sts_many[0].stats["steps"] == 1 and sts_many[1].stats["steps"] == 0 and sts_many[2].stats["steps"] == 1
