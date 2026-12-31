# SPDX-License-Identifier: MIT
"""Mission m278: generic multi-user speculative resume, host-park/disk drafter preservation,
mixed draft/no-draft batches, SlotArena decoupling, and default-on batched MTP (CPU only)."""
from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core import settings  # noqa: E402
from kyojin_core.engine import kv_disk_adapters as KDA  # noqa: E402
from kyojin_core.engine.request import Handle, Session  # noqa: E402
from kyojin_core.engine.state_iface import SlotHead  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine, _Slot  # noqa: E402
from kyojin_core.spec import batch_spec as bs_mod  # noqa: E402
from kyojin_core.spec import state_iface as si_mod  # noqa: E402
from kyojin_core.spec.heads import paired_mtp as PM  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads.mtp_head import MTPHead  # noqa: E402
from kyojin_core.spec.tap_prompt import TapPromptMixin  # noqa: E402
from tests.spec.test_graph_mtp_graph import D, V, ToyLayer, hid  # noqa: E402


def _make_kv_layer():
    """Minimal Executor-like layer with a single static KV slot (supported by state_iface.clone_prefix and rewind)."""
    ex = ToyLayer()
    del ex.state["kp"]
    kv = ex.state["kv"]
    kv["kk"] = torch.zeros(1, 256, D)
    kv["vv"] = torch.zeros(1, 256, D)
    del kv["k"]
    kv["n"] = 0
    ex.rope_delta = 0

    def run(x, pos, _fill=False):
        out = []
        for i in range(int(x.shape[0])):
            p = int(pos[i])
            kv["kk"][0, p] = x[i]
            kv["vv"][0, p] = x[i] * 0.5
            out.append(torch.tanh(x[i] + kv["kk"][0, :p + 1].mean(0) + kv["vv"][0, :p + 1].mean(0)))
        kv["n"] = int(pos[-1]) + 1
        return {"hidden": torch.stack(out)}

    ex.run = run
    return ex


class _MultiSlotHead(MTPHead):
    """MTPHead stand-in with per-slot isolated Executor instances and batched lanes()."""

    def __init__(self, seed=0, shift=1, depth=3):
        g = torch.Generator().manual_seed(seed)
        r = lambda *s: torch.randn(*s, generator=g)                   # noqa: E731
        self.be, self.eps, self.vocab, self.OPS, self.out = TorchRef(), 1e-6, V, "torch", "hidden"
        self.w = {"embed": r(V, D), "head": r(V, D), "enorm": 1 + 0.1 * r(D), "hnorm": 1 + 0.1 * r(D), "fc": 0.3 * r(D, 2 * D)}
        self.dhead, self.dvocab = self.w["head"], V
        self.tap, self.dim = "hn", D
        self.shift, self.depth = shift, depth
        self._fns, self._eager = {}, set()

    def new_executor(self):
        return _make_kv_layer()

    def lanes(self, group, tok, h, pos, rows=None):
        o = PM.get_ops("torch")
        N = len(group)
        toks = [int(t) for t in (tok.tolist() if hasattr(tok, "tolist") else tok)]
        poss = [int(p) for p in (pos.tolist() if hasattr(pos, "tolist") else pos)]
        R = len(toks) // N
        ys = []
        for i, ex in enumerate(group):
            t_i = torch.tensor(toks[i * R:(i + 1) * R], dtype=torch.long)
            h_i = h[i * R:(i + 1) * R]
            p_i = torch.tensor(poss[i * R:(i + 1) * R], dtype=torch.long)
            y_i = ex.run(self.project(t_i, h_i), p_i)["hidden"]
            ys.append(y_i)
        y = torch.cat(ys, 0)
        if rows is not None:
            idx = o.as_index_tensor(rows, y)
            y = o.gather(y, idx, 0)
        else:
            y = y if R == 1 else y[R - 1::R].contiguous()
        return self.logits(y).float(), y


def _mtp(cls, shift=1, depth=3, seed=0):
    head = _MultiSlotHead(seed=seed, shift=shift, depth=depth)
    d = cls(head, depth=depth)
    d.dev = "cpu"
    d._graph_ok = lambda: False
    return d, head


def _taps_seq(seq, start=0):
    return torch.cat([hid(t, start + j) for j, t in enumerate(seq)], 0)


# ---------------------------------------------------------------------------
# 1. Shifted-frame multi-turn reuse (zero sticky wipe) across ResumableMtp
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cls,shift", [(PM.MtpDrafter, 0), (PM.MtpDrafter, 1), (PM.ConfMtpDrafter, 1)])
def test_shifted_frame_multiturn_reuse_without_kv_wipe(cls, shift):
    dr, head = _mtp(cls, shift=shift, depth=3, seed=5)
    assert dr.cold_start is True and dr.slot_head is True

    # Turn 1: cold-resume at base=20 on a 40-token prompt
    p1 = [(3 * i + 1) % V for i in range(40)]
    dr.cold_resume(p1, 20)
    assert dr.hb == 20 and dr.ids == p1[20:] and dr.mv == 0
    dr.feed(_taps_seq(p1[20:], start=20), 0)
    tok1 = 7
    dr.push([tok1])
    d1 = dr.propose(3)
    assert len(d1) == 3

    # Simulate 4 accepted decode tokens on Turn 1
    gen1 = [tok1, 11, 13, 17]
    for k, tok in enumerate(gen1[1:], start=1):
        dr.feed(hid(gen1[k - 1], 40 + k - 1))
        dr.push([tok])
    # Commit via propose so head KV advances past Turn 1 end
    _ = dr.propose(2)
    mv_after_t1 = dr.mv
    assert mv_after_t1 >= 20

    # Turn 2: prefix hit at cached=42 (> hb=20), continuing p1 + gen1[:2] + new suffix
    p2 = p1 + gen1[:2] + [21, 22, 23, 24]
    cached2 = 42
    assert dr.can_reuse_prefix(p2, cached2)
    assert dr.reuse_prefix(p2, cached2)
    assert dr.hb == 20                                                # shifted frame preserved!
    assert dr.mv == (cached2 - 20) - shift
    assert dr.ids == p2[20:]

    # Feed suffix rows [42..46) at head pos0 = 42 - 20 = 22
    dr.feed(_taps_seq(p2[cached2:], start=cached2), cached2 - dr.hb)
    dr.push([29])
    drafts_reused = dr.propose(3)

    # Bit-exact comparison against a fresh drafter reading p2[20:] from scratch
    ref = cls(head, depth=3)
    ref.dev = "cpu"
    ref._graph_ok = lambda: False
    ref.reset(p2[20:])
    ref.feed(_taps_seq(p2[20:], start=20), 0)
    ref.push([29])
    assert drafts_reused == ref.propose(3)

    # Turn 3: cached < hb (15 < 20) must refuse reuse, then cold_resume cleanly shifts to 15
    p3 = p1[:15] + [2, 4, 6, 8, 10]
    assert not dr.can_reuse_prefix(p3, 15)
    assert not dr.reuse_prefix(p3, 15)
    dr.cold_resume(p3, 15)
    assert dr.hb == 15 and dr.ids == p3[15:] and dr.mv == 0

    # Turn 4: diverging suffix at cached > hb must refuse reuse
    dr.feed(_taps_seq(p3[15:], start=15), 0)
    p4 = p1[:15] + [9, 9, 9, 9, 9, 9]
    assert not dr.can_reuse_prefix(p4, 18)
    assert not dr.reuse_prefix(p4, 18)


def test_init_slot_dr_arms_resumable_mtp_in_shifted_frame_and_reuses_next_turn(monkeypatch):
    from tests.server.test_solo_refused_hit import _engine

    head = _MultiSlotHead(seed=3, shift=1, depth=3)
    mk = lambda: PM.ConfMtpDrafter(head, depth=3)                     # noqa: E731

    eng = _engine(slots=2)
    sid = eng.pool.open()
    eng.pool.spec_head = (mk, ("hn",))
    monkeypatch.setattr(eng, "_head_only", lambda: False)
    monkeypatch.setattr(eng.pool, "_batch_spec_ok", lambda: True)
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **k: True)
    monkeypatch.setattr(eng, "_feed", lambda _s: list(_s.ids))

    p1 = [(5 * i + 2) % V for i in range(48)]
    s1 = types.SimpleNamespace(ids=list(p1), max_new=8, n_gen=0, out=[])
    sl1 = _Slot(sid, s1, None)
    eng._init_slot_dr(sl1, cached=30)
    dr = sl1.dr
    assert dr is not None and eng.pool.sess[sid]["dr"] is dr
    assert sl1.hb == 30 and dr.hb == 30 and dr.ids == p1[30:]
    assert eng.stats["pc_hit_cold_drafter"] == 1
    assert eng.stats.get("batch_spec_no_drafter", 0) == 0

    # Feed suffix via Tick._dr_read in two slices (30..40, 40..48)
    taps = _taps_seq(p1[30:], start=30)
    eng._dr_read(sl1, taps[:10], 30, last=False)
    eng._dr_read(sl1, taps[10:], 40, last=True)
    dr.push([12])
    pend = dr.pending()
    assert pend is not None and pend[0][-1] == 12

    # Turn 2 on same session with cached=44 (> hb=30): warm reuse in shifted frame!
    p2 = p1[:44] + [1, 2, 3, 4, 5, 6]
    s2 = types.SimpleNamespace(ids=list(p2), max_new=8, n_gen=0, out=[])
    sl2 = _Slot(sid, s2, None)
    eng._init_slot_dr(sl2, cached=44)
    assert sl2.dr is dr
    assert sl2.hb == 30 and dr.hb == 30                               # kept shifted frame, no cold wipe!
    assert eng.stats["pc_hit_cold_drafter"] == 1                      # still 1!


# ---------------------------------------------------------------------------
# 2. MtpDrafter / ConfMtpDrafter mark_prefix, clone_from, park_dump / park_load
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cls,shift", [(PM.MtpDrafter, 0), (PM.ConfMtpDrafter, 1)])
def test_mtp_clone_from_and_host_park_roundtrip(cls, shift):
    src, head = _mtp(cls, shift=shift, depth=3, seed=11)
    p = [(7 * i + 3) % V for i in range(24)]
    src.reset(p)
    src.feed(_taps_seq(p[:12], start=0), 0)
    src.mark_prefix(12, hid(p[11], 11))                               # earlier turn mark at 12
    src.feed(_taps_seq(p[12:], start=12), 12)
    src.mark_prefix(24, hid(p[23], 23))                               # prompt-end mark at 24
    # Advance decode 5 tokens past prompt end (so src.mv > 24 - shift)
    dec_toks = [4, 5, 6, 7, 8]
    src.push([dec_toks[0]])
    _ = src.propose(3)
    for k, tok in enumerate(dec_toks[1:], start=1):
        src.feed(hid(dec_toks[k - 1], 24 + k - 1))
        src.push([tok])
        _ = src.propose(2)
    src_mv_before = src.mv
    assert src_mv_before > 24 - shift

    # 2a. clone_from at n=24 (without mutating src)
    p_next = p + [19, 20, 21]
    cloned = cls(head, depth=3)
    cloned.dev = "cpu"
    cloned._graph_ok = lambda: False
    assert cloned.clone_from(src, p_next, 24)
    assert src.mv == src_mv_before                                    # src untouched
    cloned.feed(_taps_seq(p_next[24:], start=24), 24)
    cloned.push([25])
    d_clone = cloned.propose(3)

    # 2b. park_dump -> drafter_restore at n=24 (HostPark path)
    payload = KDA.drafter_dump({"dr": src}, p, park=True)
    assert payload is not None and "ctx" in payload and payload["n"] == 24
    # Disk dump (park=False) remains None for non-disk_dumpable MtpDrafter
    assert KDA.drafter_dump({"dr": src}, p, park=False) is None

    sess = {}
    pool = types.SimpleNamespace(spec_head=(lambda: cls(head, depth=3), ["hn"]))
    assert KDA.drafter_restore(sess, pool, payload, p_next, 24)
    restored = sess["dr"]
    restored.dev = "cpu"
    restored._graph_ok = lambda: False
    assert restored.can_reuse_prefix(p_next, 24)
    assert restored.reuse_prefix(p_next, 24)
    restored.feed(_taps_seq(p_next[24:], start=24), 24)
    restored.push([25])
    d_parked = restored.propose(3)

    # 2c. Compare bit-exactly against a fresh drafter reading p_next from 0
    ref = cls(head, depth=3)
    ref.dev = "cpu"
    ref._graph_ok = lambda: False
    ref.reset(p_next)
    ref.feed(_taps_seq(p_next, start=0), 0)
    ref.push([25])
    d_ref = ref.propose(3)
    assert d_clone == d_ref
    assert d_parked == d_ref

    # 2d. Earlier turn cut restore (n=12 < dumped_n=24) using saved mark
    p_cut = p[:12] + [14, 15]
    sess_cut = {}
    assert KDA.drafter_restore(sess_cut, pool, payload, p_cut, 12)
    cut_dr = sess_cut["dr"]
    cut_dr.dev = "cpu"
    cut_dr._graph_ok = lambda: False
    cut_dr.feed(_taps_seq(p_cut[12:], start=12), 12)
    cut_dr.push([16])
    ref_cut = cls(head, depth=3)
    ref_cut.dev = "cpu"
    ref_cut._graph_ok = lambda: False
    ref_cut.reset(p_cut)
    ref_cut.feed(_taps_seq(p_cut, start=0), 0)
    ref_cut.push([16])
    assert cut_dr.propose(3) == ref_cut.propose(3)

    # 2e. Wrong-conversation tokens rejected cleanly
    bad = [0] * 24 + [1, 2]
    assert not restored.park_load(payload, bad, 24)


def test_mtp_park_preserves_shifted_frame_hb():
    src, head = _mtp(PM.ConfMtpDrafter, shift=1, depth=3, seed=17)
    p = [(3 * i + 2) % V for i in range(30)]
    src.cold_resume(p, 10)
    src.feed(_taps_seq(p[10:], start=10), 0)
    src.mark_prefix(30, hid(p[29], 29))
    src.push([5])
    _ = src.propose(2)

    payload = KDA.drafter_dump({"dr": src}, p, park=True)
    assert payload is not None and payload["hb"] == 10

    gs = types.SimpleNamespace(_hb=0, _dr=PM.ConfMtpDrafter(head, depth=3))
    gs._dr.dev = "cpu"
    gs._dr._graph_ok = lambda: False
    gs.disk_drafter = lambda: gs._dr
    p2 = p + [8, 9]
    assert KDA.drafter_restore({"gspec": gs}, types.SimpleNamespace(spec_head=None), payload, p2, 30)
    assert gs._hb == 10 and gs._dr.hb == 10
    assert gs._dr.can_reuse_prefix(p2, 30)


# ---------------------------------------------------------------------------
# 3. QSA kv_disk_adapters drafter_dump / drafter_restore when mv != n - 1
# ---------------------------------------------------------------------------
def test_qsa_drafter_dump_uses_qsa_snapshot_after_decode_advances():
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter

    def _qsa_drafter():
        d = PackMTPDrafter.__new__(PackMTPDrafter)
        d.depth, d.dev, d.graph, d._g, d._pool = 3, "cpu", False, {}, None
        d.state = types.SimpleNamespace(n_ctx=0)
        d.n_eager_rows = 0
        d.hdtype = torch.float32
        kv = {"kk": torch.zeros(2, 64, 8), "vv": torch.zeros(2, 64, 8), "n": 0}
        qsa = {"blk_k": torch.zeros(16, 8), "tail_k": torch.zeros(4, 8), "n": 0, "_save_tail_k": torch.zeros(4, 8)}

        class _M:
            def __init__(self):
                self.state = {"kv": kv, "qsa": qsa}
                self.D = 8
                self.nkv, self.hd = 2, 8

            def ensure(self, need, dev):
                pass

            def set_n(self, n):
                kv["n"] = int(n)
                qsa["n"] = int(n)

            def reset(self):
                kv["n"] = qsa["n"] = 0
                qsa["tail_k"].zero_()

        d.m = _M()
        d._reset_pairs([])
        return d

    src = _qsa_drafter()
    prefix = [10 + i for i in range(10)]                              # n = 10 -> nk = 9
    src.ids = list(prefix) + [99, 98, 97]
    src.m.state["kv"]["kk"][:, :12] = torch.arange(2 * 12 * 8, dtype=torch.float32).reshape(2, 12, 8)
    src.m.state["kv"]["vv"][:, :12] = torch.arange(2 * 12 * 8, dtype=torch.float32).reshape(2, 12, 8) * 2.0
    src.m.state["qsa"]["blk_k"][:3] = torch.arange(3 * 8, dtype=torch.float32).reshape(3, 8)
    snap_tail = torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8) + 100.0
    src.m.state["qsa"]["tail_k"].copy_(snap_tail)
    src.m.state["qsa"]["n"] = 9
    src.mv = 9
    src.mark_prefix(10, torch.ones(1, 8) * 7.0)
    src._snap_head(9)                                                 # snapshot tail_k at n - 1 = 9

    # Decode advances mv past 9 and mutates live tail_k + n
    src.mv = 12
    src.m.state["kv"]["n"] = 12
    src.m.state["qsa"]["n"] = 12
    src.m.state["qsa"]["tail_k"].fill_(-999.0)

    payload = KDA.drafter_dump({"dr": src}, prefix)
    assert payload is not None
    assert payload["n"] == 10
    assert payload["state"]["qsa"]["n"] == 9
    assert torch.equal(payload["state"]["qsa"]["tail_k"], snap_tail)
    assert "_save_tail_k" not in payload["state"]["qsa"]

    # Restore into a fresh QSA PackMTPDrafter
    dst = _qsa_drafter()
    sess = {}
    pool = types.SimpleNamespace(spec_head=(lambda: dst, ["hn"]))
    ids2 = prefix + [55, 56]
    assert KDA.drafter_restore(sess, pool, payload, ids2, 10)
    assert sess["dr"] is dst
    assert dst.mv == 9 and dst.m.state["qsa"]["n"] == 9
    assert torch.equal(dst.m.state["qsa"]["tail_k"], snap_tail)
    assert torch.equal(dst.m.state["qsa"]["blk_k"][:3], src.m.state["qsa"]["blk_k"][:3])
    assert torch.equal(dst.m.state["kv"]["kk"][:, :9], src.m.state["kv"]["kk"][:, :9])

    # Without a snapshot at 9, drafter_dump must refuse cleanly
    src.__dict__.pop("_qsnaps", None)
    assert KDA.drafter_dump({"dr": src}, prefix) is None


# ---------------------------------------------------------------------------
# 4. Mixed draft / no-draft batches + BatchMTPDraft SUBSET + MtpDrafter batch
# ---------------------------------------------------------------------------
def test_mixed_draft_and_no_draft_batch_spec_round(monkeypatch):
    import kyojin_core.backends.cuda.graph_decode as gd_mod
    import kyojin_core.spec.heads.mtp_gqa as mtp_mod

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

        def _graph_ok(self, n=1):
            return True

        def _batch_spec_ok(self):
            return True

        @staticmethod
        def _batch_spec_maxn():
            return 8

    class FakeBV:
        def __init__(self, execs, rows=1, wrap=None, warmups=2, total=None):
            self.execs, self.rows, self.total = execs, rows, total
            self.n_capture = self.n_eager = self.n_replay = 0

        def run(self, vt, p0s, ks=None):
            N = len(self.execs)
            if ks is not None:
                # Flat rows: slot 0 gets ks[0]+1=4 rows -> [10, 11, 42, 0]; slot 1 gets ks[1]+1=1 row -> [77]
                total = sum(ks) + N
                lg = torch.full((total, 128), -10.0)
                t0 = [10, 11, 42, 0]
                for j in range(ks[0] + 1):
                    lg[j, t0[j]] = 10.0
                lg[ks[0] + 1, 77] = 10.0
                self._o = {"hn": torch.ones(total, 8)}
                return lg
            M = self.rows
            lg = torch.full((N * M, 128), -10.0)
            targets = [[10, 11, 42, 0], [77, 0, 0, 0]]
            for i in range(N):
                for j in range(M):
                    lg[i * M + j, targets[i][j]] = 10.0
            self._o = {"hn": torch.ones(N * M, 8)}
            return lg

        def outputs(self):
            return self._o

    class FakeSubsetBD:
        SUBSET = True

        def __init__(self, drs, warmups=2):
            self.drs = list(drs)
            self.gf = types.SimpleNamespace(n_capture=0, seen=5, warm=2)
            self.seen_who = []

        def run(self, pend, who=None):
            self.seen_who.append((len(pend), list(who) if who is not None else None))
            return torch.tensor([[10, 11, 12]] * len(pend), dtype=torch.long)

    monkeypatch.setattr(gd_mod, "BatchGraphDecode", FakeBV)
    monkeypatch.setattr(mtp_mod, "BatchMTPDraft", FakeSubsetBD)
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **kw: True)
    monkeypatch.setattr(si_mod, "arm_states", lambda *a, **kw: None)
    monkeypatch.setattr(si_mod, "snapshot_states", lambda st, light=False: {"kv0": {"n": st["kv0"]["n"]}})
    monkeypatch.setattr(si_mod, "rewind_states", lambda st, s0, kept, rows=1: (rewinds.append((kept, rows)) or True))

    pool = FakePool()
    eng = BatchGraphEngine(pool, ctx=64, slots=4)
    h0, h1 = Handle(eng), Handle(eng)
    s0 = Session(1, [1, 2, 3, 4], 16, Sampling(temperature=0.0), frozenset({98}), h0)
    s1 = Session(2, [1, 2, 3, 4, 5], 16, Sampling(temperature=0.0), frozenset({99}), h1)
    s0.out, s0.n_gen = [7], 1
    s1.out, s1.n_gen = [8], 1
    sl0 = _Slot(1, s0, None, keep=True, dr=FakeDr([1, 2, 3, 4, 7]))
    sl1 = _Slot(2, s1, None, keep=False, dr=None)                     # NO drafter on slot 1!
    sl0.nxt, sl1.nxt = 7, 8
    eng.act = {1: sl0, 2: sl1}

    assert eng._can_batch_spec([sl0, sl1])                            # mixed batch allowed!
    assert not eng._can_batch_spec([sl1])                             # all-plain batch still False

    eng._bs_gates["adapt"].trial = 2
    assert eng._spec_round([sl0, sl1]) is not None

    # Slot 0 speculated: accepted [10, 11] + bonus 42
    assert s0.out == [7, 10, 11, 42]
    assert pool.sess[1]["pos"] == 7
    assert sl0.dr.fed == [(3, 8)] and sl0.dr.pushed == [10, 11, 42]
    # Slot 1 ran 0 drafts: exact next token 77, pos 5 -> 6, rewound to keep=1
    assert s1.out == [8, 77]
    assert pool.sess[2]["pos"] == 6 and sl1.nxt == 77
    assert eng._bs["bd"].seen_who == [(1, [0])]                       # only slot 0 drafted!
    assert rewinds == [(3, 4), (1, 4)]


@pytest.mark.parametrize("cls,shift", [(PM.MtpDrafter, 0), (PM.ConfMtpDrafter, 1)])
def test_batch_mtp_draft_supports_mtp_drafter_and_mixed_subset(cls, shift):
    head = _MultiSlotHead(seed=23, shift=shift, depth=3)
    d0, d2 = cls(head, depth=3), cls(head, depth=3)
    r0, r2 = cls(head, depth=3), cls(head, depth=3)
    for d in (d0, d2, r0, r2):
        d.dev = "cpu"
        d._graph_ok = lambda: False

    p0 = [1, 2, 3, 4, 5]
    p2 = [10, 11, 12, 13, 14, 15, 16]
    for d in (d0, r0):
        d.reset(p0)
        d.feed(_taps_seq(p0, start=0), 0)
        d.push([20])
    for d in (d2, r2):
        d.reset(p2)
        d.feed(_taps_seq(p2, start=0), 0)
        d.push([21])
        d.feed(hid(21, len(p2)))
        d.push([22])                                                  # 2 pending rows vs 1 pending row on d0 (ragged R_0 != R_2!)

    bd = PM.BatchMTPDraft([d0, None, d2], depth=3)
    assert bd.SUBSET is True
    got = bd.run([d0.pending(), d2.pending()], [0, 2]).tolist()
    assert got[0] == r0.propose(3)
    assert got[1] == r2.propose(3)


# ---------------------------------------------------------------------------
# 5. TapPromptMixin._draft_ingest q0 == 0 < base alignment + shifted reuse
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cls,shift", [(PM.MtpDrafter, 0), (PM.ConfMtpDrafter, 1)])
def test_tap_prompt_cold_resumes_when_q0_zero_lt_base_and_reuses_next_turn(cls, shift):
    class _ToyEngine(TapPromptMixin):
        def __init__(self):
            self.pc_on = True
            self.prefix = types.SimpleNamespace(entries={}, stale=set(), ns=0)
            self._pc_draft = None
            self._tail = (0, [], 0)

        def _tap_tail_chunks(self):
            return self._tail

    eng = _ToyEngine()
    dr, head = _mtp(cls, shift=shift, depth=3, seed=31)

    # Turn 1: trunk hit prefix cache at base=10, no cached drafter state (q=0), suffix rows 10..16
    text1 = [(3 * i + 1) % V for i in range(16)]
    ch1 = _taps_seq(text1[10:], start=10)
    eng._tail = (10, [ch1], 6)
    eng._draft_ingest(dr, text1)

    assert dr.hb == 10
    assert dr.ids == text1[10:]
    assert dr._nt == 6
    assert dr.mv == 6 - shift
    dr.push([25])
    d_t1 = dr.propose(3)

    # Compare against a fresh drafter reading text1[10:] directly
    ref1 = cls(head, depth=3)
    ref1.dev = "cpu"
    ref1._graph_ok = lambda: False
    ref1.reset(text1[10:])
    ref1.feed(ch1, 0)
    ref1.push([25])
    assert d_t1 == ref1.propose(3)

    # Turn 2: continuation text2 = text1 + [25, 26, 27], trunk hit at base=16, q=0
    # dr.continues(text2) must return 16 and reuse in shifted frame (hb stays 10)!
    text2 = text1 + [25, 26, 27]
    ch2 = _taps_seq(text2[16:], start=16)
    eng._tail = (16, [ch2], 3)
    assert dr.continues(text2) == 16
    eng._draft_ingest(dr, text2)
    assert dr.hb == 10                                                # shifted frame reused!
    assert dr.ids == text2[10:]
    dr.push([28])
    d_t2 = dr.propose(3)

    ref2 = cls(head, depth=3)
    ref2.dev = "cpu"
    ref2._graph_ok = lambda: False
    ref2.reset(text2[10:])
    ref2.feed(_taps_seq(text2[10:], start=10), 0)
    ref2.push([28])
    assert d_t2 == ref2.propose(3)


# ---------------------------------------------------------------------------
# 6. KYOJIN_SPEC_BATCH_MTP default True + opt-out via =0
# ---------------------------------------------------------------------------
def test_spec_batch_mtp_default_on_and_overridable(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_BATCH_MTP", raising=False)
    assert settings.get("KYOJIN_SPEC_BATCH_MTP") is True
    monkeypatch.setenv("KYOJIN_SPEC_BATCH_MTP", "0")
    assert settings.get("KYOJIN_SPEC_BATCH_MTP") is False
    monkeypatch.setenv("KYOJIN_SPEC_BATCH_MTP", "1")
    assert settings.get("KYOJIN_SPEC_BATCH_MTP") is True


# ---------------------------------------------------------------------------
# 7. Review regression tests (all 5 findings)
# ---------------------------------------------------------------------------
def test_half_arena_rocm_gdn_spec_plain_spec_no_crash_or_thrash(monkeypatch):
    """Spec(M=4) -> drop_bs -> plain arena(rows=1, shrinking GDN rec/conv) -> Spec(M=4) AND forced arena_arm while bs cached:
    never leaves stale host._bs or crashes in GDN rewind_rows."""
    import kyojin_core.backends.cuda.graph_decode as gd_mod
    import kyojin_core.spec.heads.mtp_gqa as mtp_mod
    from kyojin_core.graph import arena
    from kyojin_core.graph.sessions import SessionPool

    def _gdn_ex():
        ex = types.SimpleNamespace(be=types.SimpleNamespace(dev="cpu"))
        ex.state = {
            "gdn": {
                "_K": 4,
                "conv": torch.zeros(2, 8, 4),
                "rec": torch.zeros(2, 1, 4, 4),
                "_hist": 1,
                "_R": 1,
            }
        }
        return ex

    class _FakeAr:
        S = 4
        max_pos = None
        off_why = None

        def __init__(self):
            self.adopted = {}

        def holds(self, name):
            return False

        def ready(self, sid, ex):
            return self.adopted.get(sid) is ex.state["gdn"]["rec"]

        def adopt(self, sid, ex):
            self.adopted[sid] = ex.state["gdn"]["rec"]
            return True

    class _FakeDr(SlotHead):
        def __init__(self, seq):
            self.m = types.SimpleNamespace(D=8)
            self.depth = 3
            self.ext = 0
            self.seq = list(seq)

        def pending(self):
            return ([self.seq[-1]], torch.ones(1, 8), len(self.seq) - 1)

        def feed(self, h):
            pass

        def push(self, toks):
            self.seq.extend(toks)

    ar = _FakeAr()
    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(
        g=types.SimpleNamespace(config={}),
        max_ctx=64,
        max_sessions=4,
        dev="cpu",
        be=None,
        spec_head=(lambda: None, ["hn"]),
        _last_taps={},
        arena_rows=None,
        _arena=ar,
        sess={1: {"ex": _gdn_ex(), "pos": 4, "logits": None}, 2: {"ex": _gdn_ex(), "pos": 5, "logits": None}},
    )
    pool.open = lambda: 1
    pool.close = lambda sid: pool.sess.pop(sid, None)
    pool.decoder = lambda sid: None
    pool._graph_ok = lambda n=1: True
    pool._batch_spec_ok = lambda: True
    pool._batch_spec_maxn = lambda: 8

    arm_calls = []

    def _fake_arm(st, rows):
        g = st["gdn"]
        arm_calls.append(int(rows))
        g["rec"] = torch.zeros(2, int(rows), 4, 4)
        g["conv"] = torch.zeros(2, 8, 4 if rows <= 1 else 2 * 4 + int(rows) - 1)
        g["_hist"] = g["_R"] = int(rows)

    def _fake_rewind(st, s0, kept, rows=1):
        assert int(st["gdn"]["rec"].shape[1]) >= int(rows), f"GDN rec shrunk to {st['gdn']['rec'].shape[1]} < rows={rows}"
        return True

    class _FakeBV:
        def __init__(self, execs, rows=1, wrap=None, warmups=2, total=None):
            self.execs, self.rows = execs, rows
            self.n_capture = self.n_eager = self.n_replay = 0

        def run(self, vt, p0s, ks=None):
            N, M = len(self.execs), self.rows
            lg = torch.full((N * M, 32), -10.0)
            targets = [5, 6, 9, 0]                                    # reject draft 7 -> kept=3 < M=4 -> forces rewind_states!
            for i in range(N):
                for j in range(M):
                    lg[i * M + j, targets[j]] = 10.0
            self._o = {"hn": torch.ones(N * M, 8)}
            return lg

        def outputs(self):
            return self._o

    class _FakeBD:
        SUBSET = True

        def __init__(self, drs, warmups=2):
            self.gf = types.SimpleNamespace(n_capture=0, seen=5, warm=2)

        def run(self, pend, who=None):
            return torch.tensor([[5, 6, 7]] * len(pend), dtype=torch.long)

    monkeypatch.setattr(arena, "enabled", lambda: True)
    monkeypatch.setattr(arena, "spec_enabled", lambda: False)         # ROCm: plain arena ON, spec arena OFF
    monkeypatch.setattr(gd_mod, "BatchGraphDecode", _FakeBV)
    monkeypatch.setattr(mtp_mod, "BatchMTPDraft", _FakeBD)
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **k: True)
    monkeypatch.setattr(si_mod, "arm_states", _fake_arm)
    monkeypatch.setattr(si_mod, "snapshot_states", lambda st, light=False: {"gdn": {"_R": st["gdn"]["_R"]}})
    monkeypatch.setattr(si_mod, "rewind_states", _fake_rewind)

    eng = BatchGraphEngine(pool, ctx=64, slots=4)
    s0 = Session(1, [1, 2, 3, 4], 32, Sampling(temperature=0.0), frozenset(), Handle(eng))
    s1 = Session(2, [1, 2, 3, 4, 5], 32, Sampling(temperature=0.0), frozenset(), Handle(eng))
    s0.out, s0.n_gen, s1.out, s1.n_gen = [7], 1, [8], 1
    sl0 = _Slot(1, s0, None, keep=True, dr=_FakeDr([1, 2, 3, 4, 7]))
    sl1 = _Slot(2, s1, None, keep=False, dr=_FakeDr([1, 2, 3, 4, 5, 8]))
    sl0.nxt, sl1.nxt = 7, 8
    eng.act = {1: sl0, 2: sl1}
    eng._plain_rt[2] = [5, 0.01]
    for _ in range(4):
        eng._bs_gates["adapt"].ran(2, 0.01, steady=True, able=True, followed=True)
    eng._bs_gates["adapt"].trial = 2

    # 1. Spec round (M=4): arms GDN to 4 rows and suppresses plain arena while per-set bs is live
    assert eng._spec_round([sl0, sl1]) is not None
    assert pool.sess[1]["ex"].state["gdn"]["rec"].shape[1] == 4
    assert pool.arena_plain_off is True
    assert pool._arena_decode([1, 2], {1: 7, 2: 8}) is None           # no half-arena thrash while bs is live!

    # 2. Drop bs (e.g. AdaptGate drops spec): plain arena re-enabled and shrinks GDN to 1 row
    eng._drop_bs()
    assert pool.arena_plain_off is False
    pool.arena_arm([1, 2])
    assert pool.sess[1]["ex"].state["gdn"]["rec"].shape[1] == 1
    assert pool.arena_adopt(ar, 1, pool.sess[1]["ex"])

    # 3. Spec round resumes (M=4): re-arms GDN to 4 rows cleanly
    eng._bs_gates["adapt"].trial = 2
    assert eng._spec_round([sl0, sl1]) is not None
    assert pool.sess[1]["ex"].state["gdn"]["rec"].shape[1] == 4

    # 4. Even if arena_arm shrinks GDN behind an active bs, _arena_gen invalidates bs so next spec round re-arms M=4!
    bs_before = eng._bs
    pool.arena_arm([1, 2])                                            # shrinks rec to 1 row + bumps _arena_gen
    assert pool.sess[1]["ex"].state["gdn"]["rec"].shape[1] == 1
    eng._bs_gates["adapt"].trial = 2
    assert eng._spec_round([sl0, sl1]) is not None
    assert eng._bs is not bs_before
    assert pool.sess[1]["ex"].state["gdn"]["rec"].shape[1] == 4


def test_drafter_restore_disk_path_clears_stale_hb_and_syncs_gs_hb():
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter

    def _mk():
        d = PackMTPDrafter.__new__(PackMTPDrafter)
        d.depth, d.dev, d.graph, d._g, d._pool = 3, "cpu", False, {}, None
        d.state = types.SimpleNamespace(n_ctx=0)
        d.n_eager_rows = 0
        d.hdtype = torch.float32
        kv = {"kk": torch.zeros(2, 64, 8), "vv": torch.zeros(2, 64, 8), "n": 0}

        class _M:
            def __init__(self):
                self.state = {"kv": kv}
                self.D, self.nkv, self.hd = 8, 2, 8

            def ensure(self, need, dev):
                pass

            def set_n(self, n):
                kv["n"] = int(n)

            def reset(self):
                kv["n"] = 0

        d.m = _M()
        d._reset_pairs([])
        return d

    src = _mk()
    prefix = [10 + i for i in range(10)]
    src.ids = list(prefix)
    src.mv = 9
    src.m.state["kv"]["kk"][:, :9] = 1.5
    src.m.state["kv"]["vv"][:, :9] = 2.5
    src.m.state["kv"]["n"] = 9
    src.mark_prefix(10, torch.ones(1, 8) * 3.0)
    payload = KDA.drafter_dump({"dr": src}, prefix)
    assert payload is not None

    # Target previously cold-resumed at hb=50 (> n=10!) with stale taps/marks/qsnaps
    target = _mk()
    target.hb = 50
    target._taps = [(0, torch.zeros(2, 8))]
    target._mtaps = {5: (0, [1] * 5, torch.zeros(5, 8))}
    target._qsnaps = {4: ([1] * 5, torch.zeros(4, 8))}
    gs = types.SimpleNamespace(_hb=50, disk_drafter=lambda: target)
    ids2 = prefix + [99, 100]
    assert KDA.drafter_restore({"gspec": gs}, types.SimpleNamespace(spec_head=None), payload, ids2, 10)
    assert target.hb == 0 and gs._hb == 0
    assert target.mv == 9 and target.ids == ids2


def _make_indexed_layer(kind: str):
    """Executor-like layer with static KV + either KpoolStatic ('kpool') or QsaStatic ('qsa'), block size B=4."""
    ex = ToyLayer()
    kv = ex.state["kv"]
    kv["kk"] = torch.zeros(1, 256, D)
    kv["vv"] = torch.zeros(1, 256, D)
    del kv["k"]
    kv["n"] = 0
    ex.rope_delta = 0
    if kind == "kpool":
        ex.state["kp"] = {"pk": torch.zeros(64, D), "gt_buf": torch.zeros(4, D), "ik_buf": torch.zeros(4), "n": 0}
    else:
        del ex.state["kp"]
        ex.state["qsa"] = {"blk_k": torch.zeros(64, D), "tail_k": torch.zeros(4, D), "n": 0}

    def run(x, pos, _fill=False):
        out = []
        for i in range(int(x.shape[0])):
            p = int(pos[i])
            kv["kk"][0, p] = x[i]
            kv["vv"][0, p] = x[i] * 0.5
            if kind == "kpool":
                kp = ex.state["kp"]
                kp["gt_buf"][p % 4] = x[i]
                kp["ik_buf"][p % 4] = float(p + 1)
                if p % 4 == 3:
                    kp["pk"][p // 4] = kp["gt_buf"].mean(0)
                pool_feat = kp["pk"][:p // 4].mean(0) if p >= 4 else torch.zeros(D)
                tail_feat = kp["gt_buf"][:(p % 4) + 1].mean(0)
                kp["n"] = p + 1
            else:
                qs = ex.state["qsa"]
                qs["tail_k"][p % 4] = x[i]
                if p % 4 == 3:
                    qs["blk_k"][p // 4] = qs["tail_k"].mean(0)
                pool_feat = qs["blk_k"][:p // 4].mean(0) if p >= 4 else torch.zeros(D)
                tail_feat = qs["tail_k"][:(p % 4) + 1].mean(0)
                qs["n"] = p + 1
            out.append(torch.tanh(x[i] + kv["kk"][0, :p + 1].mean(0) + 0.2 * pool_feat + 0.2 * tail_feat))
        kv["n"] = int(pos[-1]) + 1
        return {"hidden": torch.stack(out)}

    ex.run = run
    return ex


@pytest.mark.parametrize("kind,cls,shift", [
    ("kpool", PM.MtpDrafter, 0),                                      # hy41 nextn kpool_mtp (TOKEN_SHIFT=0)
    ("qsa", PM.ConfMtpDrafter, 1),                                    # qsa MTP layer (TOKEN_SHIFT=1)
])
def test_mtp_clone_and_park_after_decode_on_indexed_heads(kind, cls, shift):
    head = _MultiSlotHead(seed=41, shift=shift, depth=3)
    head.new_executor = lambda: _make_indexed_layer(kind)

    src = cls(head, depth=3)
    src.dev = "cpu"
    src._graph_ok = lambda: False

    p = [(5 * i + 1) % V for i in range(10)]                          # 10 tokens (off block boundary B=4!)
    src.reset(p)
    src.feed(_taps_seq(p, start=0), 0)
    src.mark_prefix(10, hid(p[9], 9))                                 # records mark + block taps (+ QSA snap for qsa)

    # Decode 10 more tokens past prompt end so ring/tail_k moves well past block 2 (mv = 20 - shift > 10)
    dec = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    src.push([dec[0]])
    _ = src.propose(2)
    for k, tok in enumerate(dec[1:], start=1):
        src.feed(hid(dec[k - 1], 10 + k - 1))
        src.push([tok])
        _ = src.propose(2)
    assert src.mv >= 18

    # Evict _taps to also verify _mark_block_taps off-by-one fix for TOKEN_SHIFT == 0!
    src._taps = []

    p_next = p + [21, 22, 23]

    # 1. clone_from at n=10 must succeed and produce bit-identical drafts to a fresh drafter
    cloned = cls(head, depth=3)
    cloned.dev = "cpu"
    cloned._graph_ok = lambda: False
    assert cloned.clone_from(src, p_next, 10)
    cloned.feed(_taps_seq(p_next[10:], start=10), 10)
    cloned.push([25])
    d_clone = cloned.propose(3)

    # 2. park_dump -> drafter_restore at n=10 must also succeed after decode!
    payload = KDA.drafter_dump({"dr": src}, p, park=True)
    assert payload is not None and "ctx" in payload
    sess = {}
    pool = types.SimpleNamespace(spec_head=(lambda: cls(head, depth=3), ["hn"]))
    assert KDA.drafter_restore(sess, pool, payload, p_next, 10)
    restored = sess["dr"]
    restored.dev = "cpu"
    restored._graph_ok = lambda: False
    restored.feed(_taps_seq(p_next[10:], start=10), 10)
    restored.push([25])
    d_park = restored.propose(3)

    # 3. Also test soft reuse in place for TOKEN_SHIFT == 0 (verifies _mark_block_taps rb == a with evicted _taps!)
    if kind == "kpool" and shift == 0:
        assert src.reuse_prefix(p_next, 10)
        src.feed(_taps_seq(p_next[10:], start=10), 10)
        src.push([25])
        d_reuse = src.propose(3)
    else:
        d_reuse = None

    ref = cls(head, depth=3)
    ref.dev = "cpu"
    ref._graph_ok = lambda: False
    ref.reset(p_next)
    ref.feed(_taps_seq(p_next, start=0), 0)
    ref.push([25])
    d_ref = ref.propose(3)
    assert d_clone == d_ref
    assert d_park == d_ref
    if d_reuse is not None:
        assert d_reuse == d_ref


def test_qsnaps_cleared_on_reset_cold_resume_and_pruned_on_drop_past():
    head = _MultiSlotHead(seed=51, shift=1, depth=3)
    head.new_executor = lambda: _make_indexed_layer("qsa")
    dr = PM.ConfMtpDrafter(head, depth=3)
    dr.dev = "cpu"
    dr._graph_ok = lambda: False

    p = [(3 * i + 2) % V for i in range(16)]
    dr.reset(p)
    dr.feed(_taps_seq(p[:6], start=0), 0)
    dr.mark_prefix(6, hid(p[5], 5))                                   # _qsnaps[5]
    dr.feed(_taps_seq(p[6:12], start=6), 6)
    dr.mark_prefix(12, hid(p[11], 11))                                # _qsnaps[11]
    assert set(dr._qsnaps) == {5, 11}

    # _drop_past(8): keeps 5 (<= 8 - 1 = 7), drops 11 (> 7)
    dr._drop_past(8)
    assert set(dr._qsnaps) == {5}

    # cold_resume clears _qsnaps completely
    dr.cold_resume(p, 4)
    assert "_qsnaps" not in dr.__dict__

    # reset clears _qsnaps completely
    dr._qsnaps = {2: ([1, 2, 3], torch.zeros(4, D))}
    dr.reset(p)
    assert "_qsnaps" not in dr.__dict__


def test_batch_mtp_draft_direct_run_with_none_slot_in_pend():
    head = _MultiSlotHead(seed=61, shift=1, depth=3)
    d0, d2 = PM.ConfMtpDrafter(head, depth=3), PM.ConfMtpDrafter(head, depth=3)
    r0, r2 = PM.ConfMtpDrafter(head, depth=3), PM.ConfMtpDrafter(head, depth=3)
    for d in (d0, d2, r0, r2):
        d.dev = "cpu"
        d._graph_ok = lambda: False

    p0, p2 = [1, 2, 3, 4], [5, 6, 7, 8, 9]
    for d in (d0, r0):
        d.reset(p0)
        d.feed(_taps_seq(p0, start=0), 0)
        d.push([15])
    for d in (d2, r2):
        d.reset(p2)
        d.feed(_taps_seq(p2, start=0), 0)
        d.push([16])

    bd = PM.BatchMTPDraft([d0, None, d2], depth=3)
    # Direct call WITHOUT drs=who, passing None for slot 1: must filter cleanly instead of crashing!
    got = bd.run([d0.pending(), None, d2.pending()]).tolist()
    assert got == [r0.propose(3), r2.propose(3)]


def test_clone_prefix_supports_token_index_static_and_keys():
    from kyojin_core.spec.state_iface import clone_prefix

    src_static = {"mtp_idx": {"ikbuf": torch.arange(32, dtype=torch.float32).reshape(8, 4), "n": 6, "_top": 128}}
    dst_static = {"mtp_idx": {}}
    assert clone_prefix(src_static, dst_static, 4, src_pos=6) is True
    assert dst_static["mtp_idx"]["n"] == 4
    assert dst_static["mtp_idx"]["_top"] == 128
    assert torch.equal(dst_static["mtp_idx"]["ikbuf"][:4], src_static["mtp_idx"]["ikbuf"][:4])
    assert dst_static["mtp_idx"]["ikbuf"].data_ptr() != src_static["mtp_idx"]["ikbuf"].data_ptr()
    assert src_static["mtp_idx"]["n"] == 6
    assert clone_prefix(src_static, {"mtp_idx": {}}, 7, src_pos=7) is False

    src_keys = {"mtp_idx": {"ik": torch.arange(24, dtype=torch.float32).reshape(6, 4), "ipos": torch.arange(6, dtype=torch.int64)}}
    dst_keys = {"mtp_idx": {}}
    assert clone_prefix(src_keys, dst_keys, 4, src_pos=6) is True
    assert torch.equal(dst_keys["mtp_idx"]["ik"], src_keys["mtp_idx"]["ik"][:4])
    assert torch.equal(dst_keys["mtp_idx"]["ipos"], src_keys["mtp_idx"]["ipos"][:4])
    assert dst_keys["mtp_idx"]["ik"].data_ptr() != src_keys["mtp_idx"]["ik"].data_ptr()
    assert clone_prefix(src_keys, {"mtp_idx": {}}, 7, src_pos=7) is False
