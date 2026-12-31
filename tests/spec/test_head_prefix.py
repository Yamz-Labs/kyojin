"""Prefix reuse of an MTP head with an MLA latent KV + a k-pool indexer state (GLM-5.3 DSA head, spec/heads/head_prefix.py):
1. the k-pool rule on the real indexer (graph/kpool_block.buffered, NoPE form, CPU, one row per call like decode): a state rewound to n and fed the new
   rows equals a fresh state fed the prefix then the same rows, bit for bit, whenever kpool_holds() says so; when it refuses, the naive rewind
   really is wrong (the rule is needed, not only sufficient);
2. the drafter hooks (PackMTPDrafter.can_reuse_prefix / reuse_prefix / clone_from) on a GLM-layout fake head: accept / refuse, host lengths,
   queued h, a clone that copies rows + pooled groups + ring and leaves its source untouched, the kill switch."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads import head_prefix as HP  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter  # noqa: E402

D, d, H, K, Dq = 12, 8, 2, 4, 6


def _w():
    g = torch.Generator().manual_seed(9)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3                      # noqa: E731
    return dict(attn_k=r(d, D), gate=r(d, D), attn_q_b=r(H * d, Dq), proj=r(H, D), k_norm=torch.rand(d, generator=g) + .5, k_norm_bias=r(d),
                ape=r(K, d))


def _feed(be, st, x, qa, w):
    out = []
    for t in range(x.shape[0]):
        out.append(be.kpool_indexer(x[t:t + 1], qa[t:t + 1], n_head=H, head_dim=d, top_k=8, kpool=K, select_tail=True, rope_dim=0, rope_base=1e4,
                                    eps=1e-6, state=st, **w))
    return out


@pytest.mark.parametrize("n,w,holds", [(8, 15, True), (9, 11, True), (9, 12, True), (11, 12, True), (12, 20, True), (6, 6, True),
                                       (9, 13, False), (10, 17, False), (5, 9, False)])
def test_kpool_rewind_rule_on_the_real_indexer(n, w, holds):
    be, wt = TorchRef("cpu"), _w()
    torch.manual_seed(1)
    prefix, qp = torch.randn(n, D), torch.randn(n, Dq)
    old, qo = torch.randn(w - n, D), torch.randn(w - n, Dq)                 # the first continuation (rows n .. w - 1), then rewound
    new, qn = torch.randn(9, D), torch.randn(9, Dq)                         # the follow-up turn's rows from n
    a = {}
    _feed(be, a, torch.cat([prefix, old]), torch.cat([qp, qo]), wt)
    assert HP.kpool_holds(a, w, n) is holds
    a["n"] = n                                                              # the rewind (HP.rewind sets this host length)
    got = _feed(be, a, new, qn, wt)
    b = {}
    _feed(be, b, prefix, qp, wt)
    want = _feed(be, b, new, qn, wt)
    P = (n + 9) // K
    same = torch.equal(a["pk"][:P], b["pk"][:P]) and all(torch.equal(x, y) for x, y in zip(got, want))
    assert same is holds


class FakeGlmHead:
    """GLM-layout head state (MlaMoeMTP.ensure on a GPU) on the CPU: MLA latent {"k", "n"} + k-pool {pk, gt_buf, ik_buf, n}"""

    def __init__(self, cap=64, L=6):
        self.be, self.D, self.cap, self.L = NS(dev="cpu"), D, cap, L
        self.state = {"kv": {"spec": {"kind": "kv"}}, "kpool": {"spec": {"kind": "kpool", "kpool": K}}}
        self.forwards = []

    def ensure(self, need, dev):
        kv, kp = self.state["kv"], self.state["kpool"]
        if "k" not in kv:
            kv["k"], kv["n"] = torch.zeros(max(self.cap, need), self.L), 0
        if "pk" not in kp:
            kp.update(n=0, gt_buf=torch.zeros(K, d), ik_buf=torch.zeros(K, d), pk=torch.zeros(max(self.cap, need) // K + 8, d))

    def set_n(self, n):
        self.state["kv"]["n"] = int(n)
        self.state["kpool"]["n"] = int(n)

    def reset(self):
        self.set_n(0)

    def forward(self, tok, h, pos, head="last"):
        self.forwards.append((tok.tolist(), pos.tolist()))
        return None, h


def _written(cap=64):
    m = FakeGlmHead(cap)
    m.ensure(cap, "cpu")
    g = torch.Generator().manual_seed(4)
    m.state["kv"]["k"].copy_(torch.randn(m.state["kv"]["k"].shape, generator=g))
    for x in ("pk", "gt_buf", "ik_buf"):
        m.state["kpool"][x].copy_(torch.randn(m.state["kpool"][x].shape, generator=g))
    return m


def _drafter(m, ids, mn, cached):
    dr = PackMTPDrafter(m, depth=3, graph=False)
    dr.ids, dr.mv, dr.pend = list(ids), mn, []
    dr._marks = {cached: (list(ids[:cached]), torch.full((1, D), 7.0))}
    m.set_n(mn)
    return dr


@pytest.mark.parametrize("mn,cached,ok", [(30, 30, True), (31, 30, True), (32, 30, True), (33, 30, False), (40, 29, True), (40, 30, False)])
def test_drafter_reuse_prefix_accepts_by_the_ring_rule(monkeypatch, mn, cached, ok):
    ids = list(range(100, 160))
    m = _written()
    dr = _drafter(m, ids, mn, cached)
    nxt = ids[:cached] + [999, 998]                                        # the follow-up prompt: same prefix, new tokens
    assert dr.can_reuse_prefix(nxt, cached) is ok
    assert dr.reuse_prefix(nxt, cached) is ok
    if ok:
        assert m.state["kv"]["n"] == m.state["kpool"]["n"] == cached - 1 and dr.mv == cached - 1
        assert len(dr.pend) == 1 and float(dr.pend[0][0, 0]) == 7.0 and dr.ids == nxt and not m.forwards
    else:
        assert m.state["kv"]["n"] == mn                                    # refused: the head state is untouched


def test_drafter_clone_from_copies_rows_pool_and_ring():
    ids = list(range(100, 160))
    src_m = _written()
    src = _drafter(src_m, ids, 31, 30)
    before = {x: src_m.state["kpool"][x].clone() for x in ("pk", "gt_buf", "ik_buf")} | {"k": src_m.state["kv"]["k"].clone()}
    dst_m = FakeGlmHead()
    dst = PackMTPDrafter(dst_m, depth=3, graph=False)
    nxt = ids[:30] + [5, 6]
    assert dst.clone_from(src, nxt, 30)
    n = 29
    assert dst_m.state["kv"]["n"] == dst_m.state["kpool"]["n"] == n and dst.mv == n and dst.ids == nxt
    assert torch.equal(dst_m.state["kv"]["k"][:n], src_m.state["kv"]["k"][:n])
    assert torch.equal(dst_m.state["kpool"]["pk"][:n // K + 1], src_m.state["kpool"]["pk"][:n // K + 1])
    assert torch.equal(dst_m.state["kpool"]["gt_buf"], src_m.state["kpool"]["gt_buf"]) and torch.equal(dst_m.state["kpool"]["ik_buf"], src_m.state["kpool"]["ik_buf"])
    assert float(dst.pend[0][0, 0]) == 7.0 and not dst_m.forwards
    assert src.mv == 31 and src_m.state["kv"]["n"] == 31 and all(torch.equal(before[x], src_m.state["kpool"][x]) for x in ("pk", "gt_buf", "ik_buf"))
    assert torch.equal(before["k"], src_m.state["kv"]["k"])
    src2 = _drafter(_written(), ids, 40, 30)                                 # the source's ring lost the prefix's partial group: no clone
    assert not PackMTPDrafter(FakeGlmHead(), depth=3, graph=False).clone_from(src2, nxt, 30)


def test_clone_into_refuses_a_smaller_or_other_layout_dst():
    src = _written().state
    small = FakeGlmHead(cap=8)
    small.ensure(8, "cpu")
    assert not HP.clone_into(src, small.state, 29) and small.state["kv"]["n"] == 0
    other = FakeGlmHead(L=5)
    other.ensure(64, "cpu")
    assert not HP.clone_into(src, other.state, 29)


def test_clone_into_refuses_when_only_one_side_has_a_kpool():
    """src without an indexer and dst with one (or the reverse): refused, dst untouched (its k-pool length cannot go stale)"""
    src = _written().state
    no_kp = {"kv": src["kv"]}
    dst = _written()
    dst.set_n(40)
    kp_n, kv_n = dst.state["kpool"]["n"], dst.state["kv"]["n"]
    assert not HP.clone_into(no_kp, dst.state, 29)
    assert dst.state["kpool"]["n"] == kp_n and dst.state["kv"]["n"] == kv_n
    plain = {"kv": {k: (v.clone() if torch.is_tensor(v) else v) for k, v in dst.state["kv"].items()}}
    assert not HP.clone_into(src, plain, 29) and plain["kv"]["n"] == kv_n


# ---- soft resume: a head that cannot rewind to cached - 1 exactly (ring moved on / QSA state) rewinds to the last pooled-block boundary and recommits
# the rows up to cached - 2 from the kept verified taps (the blocker "a prefix hit silently drops speculation to plain")

def _with_taps(dr, lo, hi, bump=0.0):
    dr._taps = [(lo, torch.stack([torch.full((D,), float(j) + bump) for j in range(lo, hi)]))]
    return dr


@pytest.mark.parametrize("mn,cached", [(40, 30), (33, 30), (45, 31), (60, 27)])
def test_kpool_soft_resume_recommits_from_the_kept_taps(monkeypatch, mn, cached):
    ids = list(range(100, 160))
    m = _written()
    dr = _drafter(m, ids, mn, cached)
    dr._marks = {}                                                         # a live end of the previous request: no mark, kept taps only
    _with_taps(dr, 20, 60)
    nxt = ids[:cached] + [999, 998]
    assert dr._exact_refusal(nxt, cached) is not None                      # the exact rule refuses (ring moved on)
    assert dr.can_reuse_prefix(nxt, cached) and dr.reuse_refusal(nxt, cached) is None
    assert dr.reuse_prefix(nxt, cached)
    r = ((cached - 1) // K) * K
    assert [f[1] for f in m.forwards] == ([list(range(r, cached - 1))] if cached - 1 > r else [])
    assert dr.mv == cached - 1 and dr.ids == nxt
    assert len(dr.pend) == 1 and float(dr.pend[0][0, 0]) == float(cached - 1)  # h_{cached-1} queued for the first draft round


def test_kpool_soft_resume_needs_the_taps(monkeypatch):
    ids = list(range(100, 160))
    nxt = ids[:30] + [999]
    dr = _drafter(_written(), ids, 40, 30)
    dr._marks = {30: (ids[:30], torch.full((1, D), 7.0))}                  # only h_29 is held: rows 28 recommit has no tap
    assert not dr.can_reuse_prefix(nxt, 30) and not dr.reuse_prefix(nxt, 30)
    dr = _with_taps(_drafter(_written(), ids, 40, 30), 20, 60)
    assert not dr.can_reuse_prefix(ids[:29] + [5, 6], 30)                  # other tokens in the prefix


class FakeQsaHead(FakeGlmHead):
    """Qwen4 / Flash-Next layout: kv {"kk", "vv", "n"} + QSA {"blk_k", "tail_k", "n"}: a state that cannot truncate"""

    def __init__(self):
        super().__init__()
        self.state = {"kv": {"kk": torch.zeros(1, 64, 4), "vv": torch.zeros(1, 64, 4), "n": 0, "spec": {}},
                      "qsa": {"blk_k": torch.zeros(32, 4), "tail_k": torch.zeros(K, 4), "n": 0, "spec": {}}}

    def ensure(self, need, dev):
        pass

    def set_n(self, n):
        self.state["kv"]["n"] = int(n)
        self.state["qsa"]["n"] = int(n)


@pytest.mark.parametrize("cached", [30, 29, 33])
def test_qsa_head_soft_resume(cached):
    ids = list(range(100, 160))
    m = FakeQsaHead()
    dr = PackMTPDrafter(m, depth=3, graph=False)
    dr.ids, dr.mv, dr.pend = list(ids), 50, []
    _with_taps(dr, 10, 58)
    nxt = ids[:cached] + [999]
    assert dr._exact_refusal(nxt, cached) == "qsa head state cannot rewind"
    assert dr.reuse_prefix(nxt, cached)
    r = ((cached - 1) // K) * K
    assert m.state["kv"]["n"] == m.state["qsa"]["n"] == cached - 1    # kv + QSA counters resynced after the block rewind/recommit (qsa.n was r during the pass)
    assert dr.mv == cached - 1 and float(dr.pend[0][0, 0]) == float(cached - 1)
    assert [f[1] for f in m.forwards] == ([list(range(r, cached - 1))] if cached - 1 > r else [])
    dr2 = PackMTPDrafter(FakeQsaHead(), depth=3, graph=False)               # no taps kept: refuses, state untouched
    dr2.ids, dr2.mv = list(ids), 50
    assert not dr2.reuse_prefix(nxt, cached)


@pytest.mark.parametrize("cached,mn", [(30, 27), (29, 27), (33, 31)])
def test_qsa_head_soft_resume_when_the_head_lags_the_boundary(cached, mn):
    """the head committed one row short of the block boundary below cached - 1 (its last verified rows are still queued as taps): nothing to
    rewind, the missing rows are committed from the taps, instead of refusing (a prefix hit dropped speculation to plain)"""
    ids = list(range(100, 160))
    m = FakeQsaHead()
    dr = PackMTPDrafter(m, depth=3, graph=False)
    dr.ids, dr.mv, dr.pend = list(ids), mn, []
    _with_taps(dr, 10, 58)
    nxt = ids[:cached] + [999]
    r_top = ((cached - 1) // K) * K
    assert mn < r_top
    assert dr.reuse_refusal(nxt, cached) is None
    assert dr.reuse_prefix(nxt, cached)
    assert m.state["kv"]["n"] == m.state["qsa"]["n"] == cached - 1    # synced after recommitting the lagging head's rows
    assert dr.mv == cached - 1 and float(dr.pend[0][0, 0]) == float(cached - 1)
    assert [f[1] for f in m.forwards] == [list(range(mn, cached - 1))]


@pytest.mark.parametrize("layout", ["static", "packed"])
def test_clone_into_copies_every_row_tensor_of_the_layout(layout):
    """a packed store's group scales travel with its codes: codes without their scales would read as other keys"""
    def state(fill):
        kv = {"kk": torch.full((1, 32, 4), fill), "vv": torch.full((1, 32, 4), fill), "n": 0, "spec": {}}
        if layout == "packed":
            kv.update(sk=torch.full((1, 32, 2), fill), sv=torch.full((1, 32, 2), fill), _kvfmt=(4, 4))
        return {"kv": kv, "qsa": {"blk_k": torch.full((16, 4), fill), "tail_k": torch.full((K, 4), fill), "n": 0, "spec": {}}}
    src, dst = state(3.0), state(0.0)
    assert HP.clone_into(src, dst, 10, {"tail_k": torch.full((K, 4), 5.0)})
    for k in HP.kv_layout(src["kv"])[1]:
        assert bool((dst["kv"][k][:, :10] == 3.0).all()) and not dst["kv"][k][:, 10:].any()
    assert dst["kv"]["n"] == dst["qsa"]["n"] == 10 and bool((dst["qsa"]["tail_k"] == 5.0).all())
    if layout == "packed":
        other = state(0.0)
        other["kv"]["_kvfmt"] = (8, 8)
        assert not HP.clone_into(src, other, 10) and not other["kv"]["kk"].any()


def test_clone_from_uncommitted_qsa_or_kpool_source_recommits_from_taps():
    """a source that finished prefill without committing head rows yet (mv == 0, empty kv + unallocated qsa/kpool) still clones cleanly from its kept taps"""
    ids = list(range(100, 160))
    for slot_kind in ("qsa", "kpool"):
        src_m = FakeQsaHead() if slot_kind == "qsa" else FakeGlmHead()
        src_m.state = {"kv": {}, slot_kind: {}}
        src = PackMTPDrafter(src_m, depth=3, graph=False)
        src.ids, src.mv, src.pend = list(ids[:20]), 0, []
        _with_taps(src, 0, 20)
        dst_m = FakeQsaHead() if slot_kind == "qsa" else FakeGlmHead()
        dst = PackMTPDrafter(dst_m, depth=3, graph=False)
        nxt = ids[:15] + [999]
        assert src.can_reuse_prefix(nxt, 15)
        assert dst.clone_from(src, nxt, 15)
        assert dst.mv == 14 and dst.ids == nxt
        assert dst_m.state["kv"]["n"] == 14 and dst_m.state[slot_kind]["n"] == 14
        assert [f[1] for f in dst_m.forwards] == [list(range(0, 14))]
        assert len(dst.pend) == 1 and float(dst.pend[0][0, 0]) == 14.0
