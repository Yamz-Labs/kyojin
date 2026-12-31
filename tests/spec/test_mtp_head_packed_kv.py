"""MTP head KV in the trunk's packed store (KYOJIN_KV_BITS, kv/qc_static) under the batched draft (spec/heads/mtp_gqa.BatchMTPDraft).

The packed store writes a block's T rows contiguously from its first position (qc_static.write(n0 = pos[0]) on CUDA) and its causal mask
is by row index (paged_attn pre_appended_len = T). The CPU stand-in below keeps that contract with the real alloc / write / page layout
(the CPU writer is qc_rows.quant_rows_ref, the twin of the Triton writer) and reads rows back with qc_rows.dequant_rows.
Reference: one session at a time on TorchRef's fp32 attention (exact), committed pairs only, then the greedy chain."""
from kyojin_core.engine.state_iface import SlotHead
import math

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.kv import qc_rows as R  # noqa: E402
from kyojin_core.kv import qc_static as QC  # noqa: E402
from kyojin_core.spec.heads import mtp_gqa as QM  # noqa: E402

D, NH, NKV, HD, V, FF = 64, 4, 2, 32, 48, 96
CFG = {"rms_norm_eps": 1e-6, "head_dim": HD, "num_attention_heads": NH, "num_key_value_heads": NKV, "vocab_size": V, "hidden_size": D}


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * (1.0 / math.sqrt(s[-1]))  # noqa: E731
    n = lambda: 1.0 + 0.1 * torch.randn(D, generator=g)  # noqa: E731
    P = "mtp.layers.0."
    w = {"mtp.fc.weight": r(D, 2 * D), "mtp.pre_fc_norm_embed.weight": n(), "mtp.pre_fc_norm_hidden.weight": n(), "mtp.norm.weight": n(),
         "embed.weight": torch.randn(V, D, generator=g), "head.weight": r(V, D) * 4, P + "attn_norm.weight": n(), P + "ffn_norm.weight": n(),
         P + "attn.q.weight": r(2 * NH * HD, D), P + "attn.k.weight": r(NKV * HD, D), P + "attn.v.weight": r(NKV * HD, D),
         P + "attn.o.weight": r(D, NH * HD), P + "attn.q_norm.weight": 1.0 + 0.1 * torch.randn(HD, generator=g),
         P + "attn.k_norm.weight": 1.0 + 0.1 * torch.randn(HD, generator=g), P + "mlp.gate.weight": r(FF, D), P + "mlp.up.weight": r(FF, D),
         P + "mlp.down.weight": r(D, FF)}
    return w.get


class _W:
    """CPU twin of qwrite_triton.quant_cache_paged (same as tests/backends/test_kv_qc_rows.py)"""
    @staticmethod
    def quant_cache_paged(kq, qk, sk, vq, qv, sv, seq, bt, page, T):
        p0 = int(seq.reshape(-1)[0])
        for src, words, sc in ((kq, qk, sk), (vq, qv, sv)):
            w, s = R.quant_rows_ref(src.reshape(T, -1), words.shape[-1] // sc.shape[-1])
            words.view(-1, words.shape[-1])[p0:p0 + T] = w
            sc.view(-1, sc.shape[-1])[p0:p0 + T] = s


def cuda_like_gqa_static(state, q, k_new, v_new, pos, *, n_head, n_kv, head_dim, allow=None):
    """qc_static.gqa_static + attend as they run on CUDA: write at n0 = pos[0] (device), T rows contiguous, causal by row index"""
    T = q.shape[0]
    QC.write(state, k_new, v_new, pos, n_kv=n_kv, head_dim=head_dim)
    n0 = int(pos.reshape(-1)[0])
    kb, vb = state["_kvfmt"]
    rows = n0 + T
    K = R.dequant_rows(state["kk"][0, :rows], state["sk"][0, :rows], kb).reshape(rows, n_kv, head_dim).transpose(0, 1)
    Vv = R.dequant_rows(state["vv"][0, :rows], state["sv"][0, :rows], vb).reshape(rows, n_kv, head_dim).transpose(0, 1)
    g = n_head // n_kv
    qh = q.reshape(T, n_head, head_dim).half().float().transpose(0, 1)
    mask = torch.arange(rows)[None, :] <= (n0 + torch.arange(T))[:, None]
    o = F.scaled_dot_product_attention(qh, K.repeat_interleave(g, 0), Vv.repeat_interleave(g, 0), attn_mask=mask[None])
    return o.transpose(0, 1).reshape(T, n_head * head_dim)


class PackedRef(QC.QcAttnMixin, TorchRef):
    pass


class Rec:
    """records every lm_head output of a backend (draft logits per step)"""
    def __init__(self, be):
        self.out, f = [], be.lm_head

        def lm(*a, **k):
            y = f(*a, **k)
            self.out.append(y.detach().float().clone())
            return y
        be.lm_head = lm


def sequence(seed, L):
    g = torch.Generator().manual_seed(100 + seed)
    return torch.randint(0, V, (L,), generator=g), torch.randn(L, D, generator=g)


def reference(W, tk, H, P0, r, depth):
    """exact drafts of one session: all committed pairs 0 .. P0 + r - 1 in one pass, then depth - 1 greedy chain steps"""
    be = TorchRef("cpu")
    rec = Rec(be)
    m = QM.PackMTPHead(be, W, CFG)
    lg, y = m.forward(tk[:P0 + r], H[:P0 + r], torch.arange(P0 + r), head="last")
    t, yl = lg.argmax(-1), y[-1:]
    for s in range(depth - 1):
        lg, yl = m.forward(t, yl, torch.tensor([P0 + r + s]), head="last")
        t = lg.argmax(-1)
    return torch.cat(rec.out)                                     # [depth, V]


def batched(W, seqs, rounds, depth, kv_bits, monkeypatch, contig=None):
    """N sessions through one BatchMTPDraft on the packed store; per round the logits [N, depth, V] and the drafts"""
    monkeypatch.setattr(QC, "kernels", lambda: (_W, None))
    monkeypatch.setattr(QC, "gqa_static", cuda_like_gqa_static)
    monkeypatch.setenv("KYOJIN_KV_BITS", kv_bits)
    be = PackedRef("cpu")
    drs = []
    for _ in seqs:
        m = QM.PackMTPHead(be, W, CFG)
        QC.alloc(m.state["kv"], 64, NKV, HD, *QC.bits(), "cpu")
        m.state["kv"]["n"] = 0
        drs.append(QM.PackMTPDrafter(m, depth=depth, graph=False))
    bd = QM.BatchMTPDraft(drs, graph=False)
    if contig is not None:
        for d in drs:
            d._kv_packed = lambda: contig                         # force the layout (the store stays packed)
    rec = Rec(be)
    P0 = [0] * len(seqs)
    out = []
    for rnd in rounds:
        rec.out.clear()
        pend = [(tk[p:p + r].tolist(), H[p:p + r], p) for (tk, H), p, r in zip(seqs, P0, rnd)]
        drafts = bd.run(pend)
        out.append((torch.stack(rec.out, 1), drafts))
        P0 = [p + r for p, r in zip(P0, rnd)]
    return out


ROUNDS = [(3, 1), (1, 4), (4, 2), (2, 2), (1, 3)]                 # committed pairs per session and round (<= depth + 1)


def rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.mark.parametrize("kv_bits,tol", [("8,8", 0.01), ("4,4", 0.08)])         # measured max: 0.0038 / 0.050
def test_packed_head_kv_tracks_the_exact_fp32_draft(monkeypatch, kv_bits, tol):
    depth = 3
    W = weights()
    seqs = [sequence(s, 40) for s in range(2)]
    got = batched(W, seqs, ROUNDS, depth, kv_bits, monkeypatch)
    P0 = [0, 0]
    worst = 0.0
    for rnd, (lg, _) in zip(ROUNDS, got):
        for i, ((tk, H), r) in enumerate(zip(seqs, rnd)):
            ref = reference(W, tk, H, P0[i], r, depth)
            worst = max(worst, rel(lg[i, 0], ref[0]))             # the fill row (step 0); chain steps follow the drafted token
        P0 = [p + r for p, r in zip(P0, rnd)]
    assert worst < tol, worst


def test_duplicate_position_fill_breaks_the_packed_store(monkeypatch):
    """the fp16 layout (pad rows repeat the last position, last row of the block read) on the packed store: the pad rows land on the next
    rows and the read row attends over them; the contiguous layout fixes it (same store, same bits)"""
    depth = 3
    W = weights()
    seqs = [sequence(s, 40) for s in range(2)]
    good = batched(W, seqs, ROUNDS, depth, "8,8", monkeypatch)
    bad = batched(W, seqs, ROUNDS, depth, "8,8", monkeypatch, contig=False)
    P0 = [0, 0]
    eg = eb = 0.0
    for rnd, (lg, _), (lb, _) in zip(ROUNDS, good, bad):
        for i, ((tk, H), r) in enumerate(zip(seqs, rnd)):
            ref = reference(W, tk, H, P0[i], r, depth)[0]
            eg, eb = max(eg, rel(lg[i, 0], ref)), max(eb, rel(lb[i, 0], ref))
        P0 = [p + r for p, r in zip(P0, rnd)]
    assert eg < 0.01 and eb > 10 * eg, (eg, eb)                    # measured: 0.0038 vs 0.166


def test_contiguous_layout_is_detected_from_the_head_state(monkeypatch):
    W = weights()
    seqs = [sequence(0, 8)]
    monkeypatch.setattr(QC, "kernels", lambda: (_W, None))
    monkeypatch.setattr(QC, "gqa_static", cuda_like_gqa_static)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    m = QM.PackMTPHead(PackedRef("cpu"), W, CFG)
    QC.alloc(m.state["kv"], 64, NKV, HD, 4, 4, "cpu")
    bd = QM.BatchMTPDraft([QM.PackMTPDrafter(m, depth=2, graph=False)], graph=False)
    bd.run([(seqs[0][0][:2].tolist(), seqs[0][1][:2], 0)])
    assert bd.contig is True
    m2 = QM.PackMTPHead(TorchRef("cpu"), W, CFG)
    bd2 = QM.BatchMTPDraft([QM.PackMTPDrafter(m2, depth=2, graph=False)], graph=False)
    bd2.run([(seqs[0][0][:2].tolist(), seqs[0][1][:2], 0)])
    assert bd2.contig is False


def test_head_kv_env(monkeypatch):
    """default fp16 (packed drafts worse at 1u), packed by ctx only on CUDA (not ROCm) with a packed trunk KV"""
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    assert QM.head_kv_packed("cuda") is False                                    # fp16 trunk KV
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    assert QM.head_kv_packed("cuda") is False                                    # default fp16 even with a packed trunk KV
    big = QM.HEAD_KV_FP16_MAX + 1
    assert QM.head_kv_packed("cuda", big) is True and QM.head_kv_packed("cuda:1", big) is True
    assert QM.head_kv_packed("cpu", big) is False and QM.head_kv_packed(None, big) is False
    monkeypatch.setattr(torch.version, "hip", "6.2")                             # ROCm reports device 'cuda' too: fp16 there
    assert QM.head_kv_packed("cuda", big) is False
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("KYOJIN_KV_BITS", "16")
    assert QM.head_kv_packed("cuda", big) is False


def test_packed_head_kv_is_smaller():
    assert QC.kv_bytes_per_token(NKV, HD, 4, 4) / (NKV * HD * 2 * 2) == pytest.approx(0.28125)      # k4v4 + fp16 scales vs fp16 k + v


@pytest.mark.parametrize("kv_bits", ["8,8", "4,4"])
def test_batched_packed_draft_equals_one_session_on_the_same_store(monkeypatch, kv_bits):
    """batching adds nothing on top of the packed store's own error: the batched fill + chain logits equal one session at a time on its own
    packed head KV (committed pairs written contiguously, chain rows at P0 + r + s as scratch), every round and step. So the head's error vs
    fp16 is the packed store's own k4 / k8 error (the fill rows above: 0.05 / 0.004 rel), not the batching"""
    depth = 3
    W = weights()
    seqs = [sequence(s, 40) for s in range(2)]
    got = batched(W, seqs, ROUNDS, depth, kv_bits, monkeypatch)
    be = PackedRef("cpu")
    rec = Rec(be)
    solo = []
    for _ in seqs:
        m = QM.PackMTPHead(be, W, CFG)
        QC.alloc(m.state["kv"], 64, NKV, HD, *QC.bits(), "cpu")
        solo.append(m)
    P0 = [0, 0]
    for rnd, (lg, dr) in zip(ROUNDS, got):
        for i, ((tk, H), r, m) in enumerate(zip(seqs, rnd, solo)):
            rec.out.clear()
            p = P0[i]
            lg1, y = m.forward(tk[p:p + r], H[p:p + r], torch.arange(p, p + r), head="last")
            t, yl = lg1.argmax(-1), y[-1:]
            for s in range(depth - 1):
                lg1, yl = m.forward(t, yl, torch.tensor([p + r + s]), head="last")
                t = lg1.argmax(-1)
            ref = torch.cat(rec.out)
            assert torch.equal(dr[i], ref.argmax(-1))
            assert rel(lg[i], ref) < 2e-3, (i, rel(lg[i], ref))     # fp32 rounding of batched vs single linears (~1e-6), now and then
            #                                                          amplified by one quant code flip (max 2.9e-4); a layout error is >= 5e-2
        P0 = [p + r for p, r in zip(P0, rnd)]


def test_batch_engine_binds_the_head_kv_mode(monkeypatch):
    """BatchGraphEngine.from_pack binds the Qwen MTP head with fp16_kv = not head_kv_packed(dev, ctx) (fp16 at ctx 1024)"""
    want = True
    import types
    from kyojin_core.graph import sessions
    from kyojin_core.server.batch_engine import BatchGraphEngine
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_KIND", "KYOJIN_LOOKUP", "KYOJIN_SPEC_LOOKUP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("kyojin_core.spec.graph_spec.spec_enabled", lambda: True)
    monkeypatch.setattr("kyojin_core.spec.binder.forced_kind", lambda: None)
    monkeypatch.setattr("kyojin_core.spec.lookup_mix.mix_asked", lambda: False)
    monkeypatch.setattr(sessions, "SessionPool", lambda *a, **k: types.SimpleNamespace(dev=None))

    class Bound(Exception):
        pass

    def bind(pool, depth=None, fp16_kv=True):
        raise Bound(fp16_kv)
    monkeypatch.setattr(QM, "bind_spec_head", bind)
    g = types.SimpleNamespace(model_type="qwen3_5_moe", outputs=(QM.TAP,))
    pk = types.SimpleNamespace(spec_head=None, graph=g, backend=types.SimpleNamespace(dev=None), weights=lambda n: None if ".layers.1." in n else torch.zeros(1), new_state=None)
    with pytest.raises(Bound) as e:
        BatchGraphEngine.from_pack(pk, ctx=1024)
    assert e.value.args[0] is want


def test_lazily_packed_head_state_switches_to_the_contiguous_fill(monkeypatch):
    """no ensure() allocation (a backend without static_kv_ok): the packed-attention mixin packs the empty head state inside the first pass.
    The layout check runs every round, so from the next round on the draft equals the one on a store allocated up front"""
    depth = 3
    W = weights()
    seqs = [sequence(s, 40) for s in range(2)]
    ref = batched(W, seqs, ROUNDS, depth, "8,8", monkeypatch)

    class Lazy(PackedRef):                                        # QcAttnMixin's CUDA branch: an empty state under KYOJIN_KV_BITS is packed here
        def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, state, **kw):
            if not QC.is_packed(state) and "k" not in state:
                QC.alloc(state, 64, kw["n_kv"], kw["head_dim"], *QC.bits(), "cpu")
            return super().attn_gqa(q, k_new, v_new, pos, allow, state=state, **kw)
    be = Lazy("cpu")
    drs = [QM.PackMTPDrafter(QM.PackMTPHead(be, W, CFG), depth=depth, graph=False) for _ in seqs]
    bd = QM.BatchMTPDraft(drs, graph=False)
    rec = Rec(be)
    P0 = [0, 0]
    for k, rnd in enumerate(ROUNDS):
        rec.out.clear()
        bd.run([(tk[p:p + r].tolist(), H[p:p + r], p) for (tk, H), p, r in zip(seqs, P0, rnd)])
        assert bd.contig is (k > 0)
        if k > 0:
            assert rel(torch.stack(rec.out, 1), ref[k][0]) < 2e-3
        P0 = [p + r for p, r in zip(P0, rnd)]


def test_prefix_hold_row_enters_the_contiguous_packed_fill(monkeypatch):
    """667c1b12 (a prefix mark at a chunk end keeps row cached-1 queued: miss == hit) composed with the contiguous packed fill (190d6424):
    the held h_{cached-1} is the FIRST row of the session's next fill, ridx points at the session's real last row (not a pad row), the
    fill logits track the exact fp32 draft, and a miss and a later hit on the mark give bitwise-equal batched logits"""
    depth = 3
    W = weights()
    monkeypatch.setattr(QC, "kernels", lambda: (_W, None))
    monkeypatch.setattr(QC, "gqa_static", cuda_like_gqa_static)
    monkeypatch.setenv("KYOJIN_KV_BITS", "8,8")
    be = PackedRef("cpu")
    rec = Rec(be)
    plans = [(sequence(0, 8), 6), (sequence(1, 12), 11)]            # (ids [L], taps [L, D]), mark at cached: fills of R = 3 and R = 2 rows

    def drafter():
        m = QM.PackMTPHead(be, W, CFG)
        QC.alloc(m.state["kv"], 64, NKV, HD, *QC.bits(), "cpu")
        m.state["kv"]["n"] = 0
        return QM.PackMTPDrafter(m, depth=depth, graph=False)

    def read(dr, ids, h, cached, hit):                              # graph_spec.prefill: chunk [0, cached) ends at the mark, then the last chunk
        ids = ids.tolist()
        if hit:
            assert dr.reuse_prefix(ids, cached)
        else:
            dr.reset(ids)
            dr.mark_prefix(cached, h[cached - 1:cached])
            dr.prefill_chunk(h[:cached], 0)
        dr.state.n_ctx = cached
        dr.feed(h[cached:])
        dr.push([5])
        return dr.pending()

    def round_(drs, hit):
        pend = [read(d, ids, h, c, hit) for d, ((ids, h), c) in zip(drs, plans)]
        for (toks, H, P0), ((ids, h), c) in zip(pend, plans):
            assert P0 == c - 1 and torch.equal(H[0], h[c - 1]) and H.shape[0] == len(ids) - c + 1      # the held row heads the fill
        bd = QM.BatchMTPDraft(drs, graph=False)
        rec.out.clear()
        drafts = bd.run(pend)
        assert bd.contig is True
        assert bd.b.extra.tolist() == [i * bd.R + int(H.shape[0]) - 1 for i, (_, H, _) in enumerate(pend)]
        lg = torch.stack(rec.out, 1)
        for i, ((ids, h), c) in enumerate(plans):                   # one session at a time, same path, own packed store
            d1 = drafter()
            p1 = read(d1, ids, h, c, hit=False)
            rec.out.clear()
            assert torch.equal(QM.BatchMTPDraft([d1], graph=False).run([p1])[0], drafts[i])
            assert rel(lg[i], torch.stack(rec.out, 1)[0]) < 2e-3      # same bound as the batched == one session test
        return lg, pend

    drs = [drafter() for _ in plans]
    lg_miss, pend = round_(drs, hit=False)
    for i, ((toks, H, P0), ((ids, h), c)) in enumerate(zip(pend, plans)):
        tk = torch.cat([ids[1:], torch.tensor([5])])                 # pair j = (ids[j + 1], h_j); the pushed token closes the last pair
        ref = reference(W, tk, h, P0, int(H.shape[0]), depth)
        assert rel(lg_miss[i, 0], ref[0]) < 0.01, (i, rel(lg_miss[i, 0], ref[0]))
    lg_hit, _ = round_(drs, hit=True)                                # turn 2: the same prompts hit the marks (head KV rewound to cached - 1)
    assert torch.equal(lg_miss, lg_hit)


def test_clone_from_a_packed_session_keeps_the_batched_draft(monkeypatch):
    """4u with a shared prefix: a slot's drafter is CLONED from another session's (batch_engine._init_slot_dr, _dr_src). clone_from refused
    a packed head store, the slot got no drafter, and the whole batch fell back to plain decode (packed head KV 4u: 117 vs 236
    tok/s). The clone now copies the packed rows: it drafts exactly like a session that read the prompt itself, the source is untouched"""
    depth = 3
    W = weights()
    monkeypatch.setattr(QC, "kernels", lambda: (_W, None))
    monkeypatch.setattr(QC, "gqa_static", cuda_like_gqa_static)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    be = PackedRef("cpu")
    rec = Rec(be)
    ids, h = sequence(2, 12)
    c = 9

    def drafter(alloc=True):
        m = QM.PackMTPHead(be, W, CFG)
        if alloc:
            QC.alloc(m.state["kv"], 64, NKV, HD, *QC.bits(), "cpu")
            m.state["kv"]["n"] = 0
        return QM.PackMTPDrafter(m, depth=depth, graph=False)

    def tail(dr):                                                   # the rest of the prompt after the prefix, then one sampled token
        dr.state.n_ctx = c
        dr.feed(h[c:])
        dr.push([5])
        return dr.pending()

    def draft(dr, pend):
        rec.out.clear()
        d = QM.BatchMTPDraft([dr], graph=False).run([pend])
        return d, torch.stack(rec.out, 1)

    src = drafter()
    src.reset(ids.tolist())
    src.mark_prefix(c, h[c - 1:c])
    src.prefill_chunk(h[:c], 0)
    draft(src, tail(src))                                           # the source ran a round past the prefix
    snap = {k: v.clone() for k, v in src.m.state["kv"].items() if torch.is_tensor(v)}
    for alloc in (False, True):                                     # a fresh head (store not allocated yet: CPU ensure is a no-op) or allocated
        dst = drafter(alloc)
        assert dst.clone_from(src, ids.tolist(), c)
        assert QC.is_packed(dst.m.state["kv"]) and dst.m.state["kv"]["_kvfmt"] == src.m.state["kv"]["_kvfmt"]
        d_clone, lg_clone = draft(dst, tail(dst))
        own = drafter()
        own.reset(ids.tolist())
        own.mark_prefix(c, h[c - 1:c])
        own.prefill_chunk(h[:c], 0)
        d_own, lg_own = draft(own, tail(own))
        assert torch.equal(d_clone, d_own) and torch.equal(lg_clone, lg_own)
    assert all(torch.equal(src.m.state["kv"][k], v) for k, v in snap.items())       # the source store is not mutated


def test_fp16_default_round_does_not_touch_the_packed_fill_index():
    """the default (position-indexed fp16 store, duplicate fill) leaves the fill index of the id row at 0: only a packed store reads it"""
    W = weights()
    drs = [QM.PackMTPDrafter(QM.PackMTPHead(TorchRef("cpu"), W, CFG), depth=3, graph=False) for _ in range(2)]
    bd = QM.BatchMTPDraft(drs, graph=False)
    seqs = [sequence(s, 12) for s in range(2)]
    bd.run([(tk[:3].tolist(), H[:3], 0) for tk, H in seqs])
    assert bd.contig is False and bd.b.extra.tolist() == [0, 0]


def test_slot_left_without_a_drafter_is_counted_and_logged_once(capsys):
    """an eligible slot that gets no drafter makes its whole batch decode plain: count it in /v1/stats and log the reason once"""
    import collections
    import types
    from kyojin_core.server import batch_engine as BE
    eng = object.__new__(BE.BatchGraphEngine)
    eng.stats = collections.Counter()

    class NoClone(SlotHead):
        depth = 3
        m = object()

        def can_reuse_prefix(self, ids, cached):
            return True

        def clone_from(self, src, ids, cached):
            return False                                            # what a packed source returned before the clone fix
    ex = types.SimpleNamespace(state={})
    eng.pool = types.SimpleNamespace(spec_head=(NoClone, ["hn"]), _batch_spec_ok=lambda: True, g=None, arena_holds=lambda rows: (),
                                     sess={1: {"ex": ex, "_dr_src": 2, "pos": 8}, 2: {"ex": ex, "dr": NoClone(), "pos": 8}})
    eng.ctx, eng.reserve_ahead = 64, 8
    for _ in range(2):
        eng.pool.sess[1]["_dr_src"] = 2
        sl = BE._Slot(1, types.SimpleNamespace(ids=list(range(12)), max_new=4, n_gen=0), None)
        eng._init_slot_dr(sl, cached=9)
        assert sl.dr is None
    assert eng.stats["batch_spec_no_drafter"] == 2
    out = capsys.readouterr().out
    assert out.count("clone_from refused the head KV store") == 1


@pytest.mark.parametrize("hip,kv_bits,fp16_kv", [
    (None, "4,4", True),           # CUDA + packed trunk KV: the head KV stays fp16 at a short ctx (packed drafts worse at 1u)
])
def test_from_pack_binds_the_head_kv_from_the_device(monkeypatch, hip, kv_bits, fp16_kv):
    """BatchGraphEngine.from_pack passes the pool's device to head_kv_packed: the default reaches bind_spec_head"""
    import types
    from kyojin_core.graph import sessions
    from kyojin_core.server.batch_engine import BatchGraphEngine
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_KIND", "KYOJIN_LOOKUP", "KYOJIN_SPEC_LOOKUP", "KYOJIN_KV_BITS"):
        monkeypatch.delenv(k, raising=False)
    if kv_bits:
        monkeypatch.setenv("KYOJIN_KV_BITS", kv_bits)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr("kyojin_core.spec.graph_spec.spec_enabled", lambda: True)
    monkeypatch.setattr("kyojin_core.spec.binder.forced_kind", lambda: None)
    monkeypatch.setattr("kyojin_core.spec.lookup_mix.mix_asked", lambda: False)
    pool = types.SimpleNamespace(dev="cuda:0", _batch_spec_ok=lambda: False, spec_head=None)
    monkeypatch.setattr(sessions, "SessionPool", lambda *a, **k: pool)
    seen = []

    def bind(p, depth=None, fp16_kv=True):
        seen.append(fp16_kv)
        return True
    monkeypatch.setattr(QM, "bind_spec_head", bind)

    class Built(Exception):
        pass
    monkeypatch.setattr(BatchGraphEngine, "__init__", lambda self, *a, **k: (_ for _ in ()).throw(Built()))
    g = types.SimpleNamespace(model_type="qwen3_5_moe", outputs=(QM.TAP,), config={"num_hidden_layers": 2})
    pk = types.SimpleNamespace(spec_head=None, graph=g, backend=types.SimpleNamespace(dev="cuda:0"), weights=lambda n: None if ".layers.1." in n else torch.zeros(1), new_state=None)
    with pytest.raises(Built):
        BatchGraphEngine.from_pack(pk, ctx=1024, slots=4)
    assert seen == [fp16_kv]


@pytest.mark.parametrize("kv_bits", [None, "4,4", "16"])
@pytest.mark.parametrize("hip", [None, "6.2"])
def test_library_and_server_share_one_head_kv_default(monkeypatch, kv_bits, hip):
    """ONE default for the MTP head KV: the library (pack_mtp_drafter -> PackMTPHead(be, W, cfg)) and the server (batch_engine ->
    bind_spec_head(pool, fp16_kv=not head_kv_packed(dev))) store it the same way for every trunk KV / backend"""
    import inspect
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False) if kv_bits is None else monkeypatch.setenv("KYOJIN_KV_BITS", kv_bits)
    monkeypatch.setattr(torch.version, "hip", hip)
    assert inspect.signature(QM.PackMTPHead.__init__).parameters["fp16_kv"].default is None
    assert inspect.signature(QM.bind_spec_head).parameters["fp16_kv"].default is None
    W = weights()
    lib = QM.PackMTPHead(TorchRef("cpu"), W, CFG)                                    # library path: pack_mtp_drafter builds it without fp16_kv
    for dev in ("cuda", "cuda:0", "cpu", None):
        srv = QM.PackMTPHead(TorchRef("cpu"), W, CFG, fp16_kv=not QM.head_kv_packed(dev))  # server path: batch_engine -> bind_spec_head
        assert lib.kv_packed(dev) == srv.kv_packed(dev) == QM.head_kv_packed(dev), (dev, kv_bits, hip)


def test_head_kv_default_by_ctx(monkeypatch):
    """fp16 up to head_kv_fp16_max(), packed above it (CUDA, packed trunk KV); unknown ctx = fp16;
    ROCm and an fp16 trunk KV stay fp16 at any ctx"""
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    m = QM.head_kv_fp16_max()
    assert m == QM.HEAD_KV_FP16_MAX
    assert QM.head_kv_packed("cuda", m) is False and QM.head_kv_packed("cuda", m + 1) is True
    assert QM.head_kv_packed("cuda", 251904) is True and QM.head_kv_packed("cuda", 33280) is False
    assert QM.head_kv_packed("cuda") is False and QM.head_kv_packed(None, 251904) is False
    monkeypatch.setattr(QM, "HEAD_KV_FP16_MAX", 65536)
    assert QM.head_kv_packed("cuda", 65537) is True and QM.head_kv_packed("cuda", 65536) is False
    monkeypatch.setattr(QM, "HEAD_KV_FP16_MAX", m)
    monkeypatch.setattr(torch.version, "hip", "6.2")
    assert QM.head_kv_packed("cuda", 251904) is False
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("KYOJIN_KV_BITS", "16")
    assert QM.head_kv_packed("cuda", 251904) is False
    mtp = object.__new__(QM.PackMTPHead)                                              # the library head shares the rule through its ctx
    mtp.fp16_kv, mtp.ctx = None, 251904
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    assert mtp.kv_packed("cuda") is True
    mtp.ctx = None
    assert mtp.kv_packed("cuda") is False

