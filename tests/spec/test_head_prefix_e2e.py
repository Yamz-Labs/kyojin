"""End to end prefix reuse of the GLM-5.3 MTP head (spec/heads/mtp_head.PackMTPHead driven by PackMTPDrafter, real CPU k-pool indexer and MoE):
a follow-up turn that hits the cached prefix (reuse_prefix / clone_from on the drafter of the previous turn) gives the same head state
(latent rows, pooled groups, ring) and the same drafts as the miss path (a fresh drafter prefilled with the same prompt, split at the mark
like graph_spec.prefill does), bit for bit. Rows the previous turn committed past cached - 1 are accepted only where the k-pool ring still
holds the prefix's partial group (head_prefix.kpool_holds); a refused case really differs when forced. A head with a "qsa" state
(qwen4_exp) still refuses every prefix hit.

The only shim: TorchRef.attn_mla keeps an append-style cat store on the CPU; StaticMLA gives it the GPU layout (one position-indexed
[cap, kv_lora + rope] latent tensor + a host length "n", rows at or past the query position never read), which is what the reuse rewinds.

Mutation record (head_prefix.py): kpool_holds always True, rewind keeping the k-pool length, clone skipping the ring, aligned cuts refused:
each fails here; the old mtp_gqa.py (before the reuse) fails every accepted case. Copying one pooled group less in clone_into is not
caught and is equivalent: the dropped row is the partial group's, which kpool_update_step rewrites from the ring before any read."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads import head_prefix as HP  # noqa: E402
from kyojin_core.spec.heads.mtp_head import PackMTPHead  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter  # noqa: E402

D, V, NH, LORA, ROPE, NOPE, VD, QL, IH, ID, KP, E, TOPK, FF = 16, 40, 2, 8, 4, 8, 8, 8, 2, 8, 4, 4, 2, 8
CFG = dict(num_hidden_layers=1, rms_norm_eps=1e-6, hidden_size=D, vocab_size=V, num_attention_heads=NH, kv_lora_rank=LORA, qk_rope_head_dim=ROPE,
           index_n_heads=IH, index_head_dim=ID, index_topk=8, index_kpool=KP, num_experts_per_tok=TOPK, n_routed_experts=E)


class StaticMLA(TorchRef):
    def attn_mla(self, q, kva, pos, allow=None, *, state, **k):
        if "n" not in state or not torch.is_tensor(state.get("k")) or "pos" in state:
            return super().attn_mla(q, kva, pos, allow, state=state, **k)
        R, P = k["kv_lora"], k["rope_dim"]
        p0 = int(pos[0])
        kc = torch.cat([kva[:, :R], self.rope_heads(kva[:, R:], pos, dims=P, base=k.get("rope_base", 1e4), mode="norm")], -1)
        tmp = {"k": state["k"][:p0].clone(), "pos": torch.arange(p0, dtype=pos.dtype)}
        out = super().attn_mla(q, kva, pos, allow, state=tmp, **k)
        state["k"][pos] = kc.to(state["k"].dtype)
        return out


class CpuMlaMoeMTP(PackMTPHead):
    def ensure(self, need, dev):
        kv = self.state["kv"]
        if "k" not in kv:
            kv["k"], kv["n"] = torch.zeros(256, LORA + ROPE), 0
        kp = self.state["kpool"]
        if "pk" not in kp:
            kp.update(n=0, gt_buf=torch.zeros(KP, ID), ik_buf=torch.zeros(KP, ID), pk=torch.zeros(256 // KP + 8, ID))
            kp["_gend"] = torch.arange(kp["pk"].shape[0]) * KP + (KP - 1)
            kp["_save_gt_buf"], kp["_save_ik_buf"] = torch.empty(KP, ID), torch.empty(KP, ID)


def _weights():
    g = torch.Generator().manual_seed(11)
    r = lambda *s: torch.randn(*s, generator=g) * 0.4                     # noqa: E731
    one = lambda n: torch.rand(n, generator=g) + 0.5                      # noqa: E731
    L = "layers.1"
    w = {"embed.weight": r(V, D), "head.weight": r(V, D), f"{L}.mtp.enorm.weight": one(D), f"{L}.mtp.hnorm.weight": one(D),
         f"{L}.mtp.eh_proj.weight": r(D, 2 * D), f"{L}.mtp.shared_head_norm.weight": one(D), f"{L}.attn_norm.weight": one(D),
         f"{L}.ffn_norm.weight": one(D), f"{L}.attn.q_a.weight": r(QL, D), f"{L}.attn.q_a_norm.weight": one(QL),
         f"{L}.attn.q_b.weight": r(NH * (NOPE + ROPE), QL), f"{L}.attn.kv_a.weight": r(LORA + ROPE, D), f"{L}.attn.kv_a_norm.weight": one(LORA),
         f"{L}.attn.kv_b.weight": r(NH * (NOPE + VD), LORA), f"{L}.attn.o.weight": r(D, NH * VD), f"{L}.moe.router.weight": r(E, D),
         f"{L}.moe.experts.gate.weight": r(E, FF, D), f"{L}.moe.experts.up.weight": r(E, FF, D), f"{L}.moe.experts.down.weight": r(E, D, FF),
         f"{L}.attn.indexer.k.weight": r(ID, D), f"{L}.attn.indexer.q_b.weight": r(IH * ID, QL), f"{L}.attn.indexer.k_norm.weight": one(ID),
         f"{L}.attn.indexer.k_norm.bias": r(ID), f"{L}.attn.indexer.proj.weight": r(IH, D), f"{L}.attn.indexer.compressor.ape": r(KP, ID),
         f"{L}.attn.indexer.compressor.gate.weight": r(ID, D)}
    return w.get


W = _weights()
TAPS = torch.randn(200, D, generator=torch.Generator().manual_seed(5))   # trunk taps by position (the prefix is shared, so are its taps)
TAPS2 = torch.randn(200, D, generator=torch.Generator().manual_seed(6))  # taps of the follow-up turn past the hit


def _drafter():
    return PackMTPDrafter(CpuMlaMoeMTP(StaticMLA("cpu"), W, CFG, kind="mla_moe"), depth=3, graph=False)


def _prefill(dr, ids, taps, cached, end):
    """graph_spec.prefill on a drafter: chunk [0, cached) with the mark at cached (split there), then rows cached .. end - 1 fed for the
    first draft round; ids holds the token after row end - 1 (the first sampled token) like the server's push"""
    dr.reset(ids)
    dr.mark_prefix(cached, taps[cached - 1:cached])
    dr.prefill_chunk(taps[:cached], 0)
    dr.state.n_ctx = cached
    dr.feed(taps[cached:end])


def _draft(dr):
    toks, H, P0 = dr.pending()
    return dr._draft(toks, H, P0).tolist()


def _snap(dr):
    """the live head state after a draft round: committed latent rows [0, mn), complete pooled groups, the ring slots of the partial group
    (slots past it are stale scratch, rewritten before the group's pk is formed: a second round checks that they stay invisible)"""
    st, n = dr.m.state, dr.mv
    s = n % KP
    return (st["kv"]["k"][:n].clone(), st["kpool"]["pk"][:n // KP].clone(), st["kpool"]["gt_buf"][:s].clone(), st["kpool"]["ik_buf"][:s].clone())


def _rounds(dr, nxt, cached):
    """the state right at the hit (committed rows, k-pool length, complete groups, partial ring), then two draft rounds of the follow-up turn:
    rows cached .. E1 - 1 then E1 .. len(nxt) - 2 (taps of the new turn)"""
    E1 = len(nxt) - 7
    out = [((dr.mv, int(dr.m.state["kpool"]["n"])), _snap(dr))]
    dr.feed(TAPS2[cached:E1])
    out.append((_draft(dr), _snap(dr)))
    dr.feed(TAPS2[E1:len(nxt) - 1])
    out.append((_draft(dr), _snap(dr)))
    return out


def _same(a, b):
    return all(da == db and all(torch.equal(x, y) for x, y in zip(sa, sb)) for (da, sa), (db, sb) in zip(a, b))


def _close(a, b):
    """same drafts, same state up to float noise: the soft resume recommits the last rows in a smaller batch than the miss prefilled them in"""
    return all(da == db and all(torch.allclose(x, y, atol=1e-5, rtol=1e-5) for x, y in zip(sa, sb)) for (da, sa), (db, sb) in zip(a, b))


def _turn1(cached, mn, ids1):
    """the previous turn: prompt ids1[:cached] (mark at cached), then rows up to mn committed (its answer), as the hit's source"""
    dr = _drafter()
    _prefill(dr, ids1, TAPS, cached, cached + 1)
    _draft(dr)                                                          # the first draft round commits the queued rows
    if mn > dr.mv:
        dr._mtp_fill(ids1[dr.mv + 1:mn + 1], TAPS[dr.mv:mn], dr.mv)
        dr.mv = mn
    return dr


def _miss(nxt, cached):
    dr = _drafter()
    _prefill(dr, nxt, TAPS, cached, cached)
    return _rounds(dr, nxt, cached)


def _hit(src, nxt, cached, clone):
    dr = _drafter() if clone else src
    ok = dr.clone_from(src, nxt, cached) if clone else dr.reuse_prefix(nxt, cached)
    if not ok:
        return None
    dr.state.n_ctx = cached
    return _rounds(dr, nxt, cached)


IDS1 = [(7 * i + 3) % V for i in range(60)]


@pytest.mark.parametrize("clone", [False, True])
@pytest.mark.parametrize("cached,mn,ok", [(23, 22, True), (23, 23, True), (23, 24, True), (23, 25, False), (23, 31, False), (21, 31, True),
                                          (27, 28, True), (27, 29, False), (25, 24, True), (29, 40, True), (24, 23, False), (24, 33, False),
                                          (28, 30, False)])
def test_prefix_hit_equals_miss_glm_head(monkeypatch, clone, cached, mn, ok):
    nxt = IDS1[:cached] + [(5 * i + 1) % V for i in range(14)]             # the follow-up turn: same prefix, 13 new tokens
    src = _turn1(cached, mn, IDS1)
    assert src.mv == max(mn, src.mv)
    assert HP.kpool_holds(src.m.state["kpool"], src.mv, cached - 1) is ok
    want = _miss(nxt, cached)
    got = _hit(src, nxt, cached, clone)
    if not ok:
        # the exact rewind / clone refuses, but the soft resume (rewind to the last k-pool group boundary, recommit the rows up to cached - 2 from
        # the kept prefill taps) continues the same slot, or a fresh slot cloned from it (a batched warm-prefix slot), and must equal the miss
        # (same drafts, state within float noise)
        assert src.reuse_refusal(nxt, cached) is None and src._exact_refusal(nxt, cached) is not None
        assert got is not None and _close(got, want)
        return
    assert got is not None and _same(got, want)


def test_soft_clone_leaves_the_source_untouched(monkeypatch):
    """a soft clone copies the source's first r rows and recommits the rest in the clone: the source keeps its rows, length and taps"""
    cached, mn = 23, 31
    nxt = IDS1[:cached] + [(5 * i + 1) % V for i in range(14)]
    src = _turn1(cached, mn, IDS1)
    before = (src.mv, list(src.ids), _snap(src), [(q0, G.clone()) for q0, G in src._taps])
    dr = _drafter()
    assert dr.clone_from(src, nxt, cached) and dr.mv == cached - 1
    assert (src.mv, list(src.ids)) == before[:2] and all(torch.equal(x, y) for x, y in zip(_snap(src), before[2]))
    assert [q0 for q0, _ in src._taps] == [q0 for q0, _ in before[3]] and all(torch.equal(a, b) for (_, a), (_, b) in zip(src._taps, before[3]))


def test_refused_case_really_differs_when_forced(monkeypatch):
    """cached - 1 = 22 is mid-group (k = 4) and the previous turn committed rows into the next group: the ring lost slot 0 of row 22's group"""
    cached, mn = 23, 31
    nxt = IDS1[:cached] + [(5 * i + 1) % V for i in range(14)]
    src = _turn1(cached, mn, IDS1)
    want = _miss(nxt, cached)
    monkeypatch.setattr(HP, "kpool_holds", lambda kp, w, n: True)
    got = _hit(src, nxt, cached, False)
    assert got is not None and not _same(got, want)


def test_a_qsa_head_soft_clones(monkeypatch):
    """qwen4_exp keeps a "qsa" state: the exact rewind of a QSA head stays refused without a snapshot, but the soft path
    (boundary blk_k copy + kept taps) clones and resumes it like any other state"""
    src = _turn1(21, 22, IDS1)
    nxt = IDS1[:21] + [1, 2, 3]
    assert src.can_reuse_prefix(nxt, 21)
    qsa = lambda v: {"tail_k": torch.full((KP, 3), v), "blk_k": torch.full((16, 3), v), "n": 0}  # noqa: E731
    src.m.state["qsa"] = qsa(7.0)
    assert src._exact_refusal(nxt, 21) == "qsa head state cannot rewind"
    assert not src.can_reuse_prefix_exact(nxt, 21)
    dr = _drafter()
    dr.m.ensure(64, "cpu")
    dr.m.state["qsa"] = qsa(0.0)
    assert dr.clone_from(src, nxt, 21) and dr.mv == 20
    got = dr.m.state["qsa"]
    assert bool((got["blk_k"][:20 // KP] == 7.0).all()) and not got["tail_k"].any() and got["n"] == 20
