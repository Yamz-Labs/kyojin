"""No-split prefill marks (CPU, toy executors + the torch_ref QSA / PLE ops):
- a pool whose recurrent slots tap their state at the marks inside the forward (state_iface.prefix_taps_at) is not split at marks on the tap
  grain: fewer forwards, same tokens, the head sees the split prefill's calls in the same order, and every marked snapshot (mark_prefix) equals
  the split's one, restoring to the state a prefill of the marked prefix alone reaches;
- a mark off the grain still stops the forward; a slot that could not tap leaves the mark untaken (never a snapshot of a state past it);
- the torch_ref QSA indexer and PLE n-gram taps equal the state a split call leaves at the mark;
- the engine aligns its cuts down to the tap grain."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_ref as TR  # noqa: E402
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

V = 17
G = 4


class _Be:
    dev = "cpu"


class TapEx:
    """next token of row t = (tok[t-1] + tok[t]) % 4; slot s = row-counter KV {k, n}; slot r = an in-place recurrent slot {S, hist} (running
    sum of the rows, a toy GDN) whose op taps S after the rows asked (tap_take / tap_put) on a grain of G rows, unless can_tap is False"""

    def __init__(self, can_tap=True, grain=G):
        self.be = _Be()
        self.state = {"s": {"spec": {"kind": "kv"}}, "r": {}}
        self.forwards, self.can_tap, self.grain = [], can_tap, grain

    def run(self, tokens, pos, head_rows="last"):
        self.forwards.append((int(pos[0]), int(pos.numel())))
        st, r = self.state["s"], self.state["r"]
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(4096, dtype=torch.long), 0
        assert int(pos[0]) == st["n"], "rows must follow the live length"
        st["k"][pos] = tokens
        st["n"] = int(pos[-1]) + 1
        if "S" not in r:
            r["S"], r["hist"] = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
        r["_tap_ok"] = self.grain
        T = int(tokens.numel())
        cs = r["S"] + torch.cumsum(tokens, 0)
        for m, rr in SI.tap_take(r, T):
            if self.can_tap and rr % self.grain == 0:
                SI.tap_put(r, m, {"S": cs[rr - 1:rr].clone(), "hist": cs[rr - 1:rr].clone()})
        r["S"].copy_(cs[-1:])
        r["hist"] = r["S"].clone()
        k = st["k"]
        prev = torch.where(pos > 0, k[(pos - 1).clamp(min=0)], torch.zeros_like(pos))
        nxt = (prev + tokens) % 4
        lg = torch.nn.functional.one_hot(nxt, V).float()
        return {"logits": lg, "h": lg.clone() + pos[:, None].float()}


class SeqHead:
    def __init__(self):
        self.state, self.log = types.SimpleNamespace(n_ctx=0), []

    def reset(self, ids):
        pass

    def push(self, toks):
        pass

    def propose(self, k):
        return []

    def mark_prefix(self, pos, h):
        self.log.append(("mark", int(pos), h[:, -1].tolist()))

    def prefill_chunk(self, x, a):
        self.log.append(("chunk", int(a), x[:, -1].tolist()))

    def feed(self, x):
        self.log.append(("feed", None, [] if x is None else x[:, -1].tolist()))


def _head_seen(log, n):
    """what the head saw of the prefill: its marks (position, tap row) in order and the rows it read (chunks, the tail's feed), in order; the
    chunk grid itself follows the forwards"""
    end = next(i for i, e in enumerate(log) if e[:2] == ("mark", n))
    log = log[:end + 2]
    return [e for e in log if e[0] == "mark"], [r for e in log if e[0] != "mark" for r in e[2]]


IDS = [1, 2, 3, 1, 3, 2, 2, 1, 3, 3, 1, 2, 2, 3, 1, 1, 2, 3, 3, 2, 1, 2, 3, 1, 1]


def _run(monkeypatch, split, marks, plain=False, chunk=16, **kw):
    ex, head = TapEx(**kw), SeqHead()
    dec = gsm.PlainDecode(ex, graph=False) if plain else gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
    monkeypatch.setattr(gsm, "_default_prefill_chunk", lambda be, prompt_len=0: chunk)
    if not plain:
        monkeypatch.setattr(dec, "_prefill_chunk", lambda n=0: chunk)
    if split:
        monkeypatch.setattr(gsm, "marks_split", lambda d: True)
    dec.generate(IDS[:3], 2)                                          # an earlier prompt on this decoder: its pool's answer is known
    ex.forwards.clear()
    head.log.clear()
    sess, snaps = {"ex": ex}, []

    def on_mark():
        m = marks[len(snaps)]
        took = SI.mark_prefix(sess, IDS[:m], lead=m != marks[-1])
        snaps.append((m, took, None if m != marks[-1] else (sess.get("psnap") or (None, None))[1]))

    out = dec.generate(list(IDS), 10, mark_at=marks, on_mark=on_mark)
    pf = [f for f in ex.forwards if f[0] < len(IDS)]
    monkeypatch.undo()
    return out, head.log, snaps, pf, sess, ex


def _eq(a, b):
    """snapshot structures equal (tensors by value)"""
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return a == b


def _fresh_state(m):
    ex = TapEx()
    ex.run(torch.tensor(IDS[:m]), torch.arange(m))
    return ex.state


def _same_state(a, b):
    assert a["s"]["n"] == b["s"]["n"] and torch.equal(a["r"]["S"], b["r"]["S"])


@pytest.mark.parametrize("plain", [False, True])
@pytest.mark.parametrize("marks,n_split,n_free", [((4, 12), 3, 2), ((8, 20), 3, 2), ((12,), 2, 2), ((20,), 3, 2)])
def test_tapped_prefill_reads_past_grain_marks(monkeypatch, plain, marks, n_split, n_free):
    out_s, log_s, sn_s, pf_s, ss, _ = _run(monkeypatch, True, marks, plain)
    out_n, log_n, sn_n, pf_n, sn, ex = _run(monkeypatch, False, marks, plain)
    assert out_n == out_s
    if not plain:
        assert _head_seen(log_n, len(IDS)) == _head_seen(log_s, len(IDS))    # same marks (place, tap row), same rows in the same order
    assert (len(pf_s), len(pf_n)) == (n_split, n_free) and sum(n for _, n in pf_n) == len(IDS)
    assert [m for m, _, _ in sn_n] == list(marks) and all(t for _, t, _ in sn_n)
    assert _eq(sn_s[-1][2], sn_n[-1][2])                             # the prompt-end snapshot: the split's one
    assert _eq([(len(e[0]), e[1]) for e in sn["lead_snaps"]], [(len(e[0]), e[1]) for e in ss["lead_snaps"]])
    assert all("_at" not in st and "_tap_rows" not in st for st in ex.state.values())        # taps cleared at the prefill end
    m = marks[-1]
    assert SI.restore_prefix(ex.state, sn["psnap"][1])
    _same_state(ex.state, _fresh_state(m))


def test_off_grain_mark_still_stops_the_forward(monkeypatch):
    marks = (6, 14)
    out_s, _, sn_s, pf_s, _, _ = _run(monkeypatch, True, marks)
    out_n, _, sn_n, pf_n, sn, ex = _run(monkeypatch, False, marks)
    assert out_n == out_s and pf_n == [(0, 6), (6, 16), (22, 3)] and pf_s == [(0, 6), (6, 8), (14, 11)]
    assert _eq(sn_s[-1][2], sn_n[-1][2])
    assert SI.restore_prefix(ex.state, sn["psnap"][1])
    _same_state(ex.state, _fresh_state(14))


def test_a_slot_that_could_not_tap_leaves_the_mark_untaken(monkeypatch):
    out_n, _, sn_n, pf_n, sn, _ = _run(monkeypatch, False, (12,), can_tap=False)
    assert pf_n == [(0, 16), (16, 9)] and sn_n == [(12, 0, None)] and "psnap" not in sn


def test_prefix_taps_at_needs_every_slot():
    ex = TapEx()
    assert SI.prefix_taps_at(ex.state) is None                       # nothing read yet
    ex.run(torch.tensor([1, 2]), torch.arange(2))
    assert SI.prefix_taps_at(ex.state) is True and SI.tap_grain(ex.state) == G
    del ex.state["r"]["_tap_ok"]
    assert SI.prefix_taps_at(ex.state) is False                     # a recurrent slot without taps: the split stays
    ex.state["r"]["_tap_ok"] = 64
    assert SI.tap_grain(ex.state) == 64


def test_tap_take_moves_past_each_call():
    st = {"_tap_ok": 1}
    SI.tap_rows({"x": st}, 10, 40, [15, 30, 40, 50, 10])
    assert st["_tap_req"] == frozenset({15, 30, 40})
    assert SI.tap_take(st, 8) == [(15, 5)] and SI.tap_take(st, 12) == [(30, 12)] and SI.tap_take(st, 10) == [(40, 10)]
    assert SI.tap_take(st, 5) == [] and "_tap_rows" not in st
    SI.tap_put(st, 30, {"S": 1})
    assert SI.taps_ready({"x": st}, 30) and not SI.taps_ready({"x": st}, 15)
    v = SI._tapped(st, 30)
    assert v["S"] == 1 and "_at" not in v and 30 not in st["_at"]
    SI.tap_rows({"x": st}, 0, 0)
    assert "_at" not in st and "_tap_req" not in st


@pytest.fixture
def tap_on(monkeypatch):
    monkeypatch.setattr(SI, "tap_device", lambda dev: True)
    monkeypatch.setattr(SI, "block_taps", lambda dev: True)


@pytest.mark.parametrize("m", [5, 8, 13])
def test_qsa_indexer_tap_equals_the_split(tap_on, m):
    be, g = TR.TorchRef("cpu"), torch.Generator().manual_seed(1)
    D, T = 32, 21
    w = dict(n_head=2, head_dim=8, budget=8, compress_ratio=4, rope_dim=4, rope_base=10000.0, eps=1e-6,
             qk=torch.randn(24, D, generator=g) * 0.1, q_norm=torch.zeros(8), k_norm=torch.zeros(8))
    x = torch.randn(T + 3, D, generator=g)
    st_s = {"max_ctx": 64}
    be.qsa_indexer(x[:3], torch.arange(3), state=st_s, **w)
    st_n = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st_s.items()}
    be.qsa_indexer(x[3:3 + m], torch.arange(3, 3 + m), state=st_s, **w)
    snap_s = SI._snap_slot(st_s)
    SI.tap_rows({"q": st_n}, 3, 3 + T, [3 + m])
    be.qsa_indexer(x[3:], torch.arange(3, 3 + T), state=st_n, **w)
    snap_n = SI._snap_slot(SI._tapped(st_n, 3 + m))
    n_s, tk_s, bk_s = snap_s[2]
    n_n, tk_n, bk_n = snap_n[2]
    assert n_s == n_n == 3 + m
    torch.testing.assert_close(bk_s, bk_n, rtol=0, atol=1e-6)              # CPU GEMM rounding follows the call's row count (1 ulp)
    rem_s, rem_n = int(n_s) % 4, int(n_n) % 4
    torch.testing.assert_close(tk_s[:rem_s], tk_n[:rem_n], rtol=0, atol=1e-6)


@pytest.mark.parametrize("m", [1, 3, 9])
def test_ple_ngram_tap_equals_the_split(tap_on, m):
    be, g = TR.TorchRef("cpu"), torch.Generator().manual_seed(2)
    hc, D, E, T = 2, 8, 6, 14
    nh = 4
    w = dict(hc=hc, eps=1e-6, ngram_size=3, heads_per_ngram=2, eos_token_id=1, conv_k=3,
             key=torch.randn(hc * D, nh * E, generator=g) * 0.1, value=torch.randn(D, nh * E, generator=g) * 0.1,
             norm_key=torch.zeros(hc * D), norm_query=torch.zeros(hc * D), norm_conv=torch.zeros(hc * D),
             conv1d=torch.randn(hc * D, 3, generator=g) * 0.1, layer_multipliers=torch.arange(1, 5),
             head_vocab_sizes=torch.full((4,), 50), head_offsets=torch.arange(4) * 50, table=torch.randn(200, E, generator=g))
    x = torch.randn(T + 4, hc, D, generator=g)
    tok = torch.randint(2, 40, (T + 4,), generator=g)
    st_s = {}
    be.ple_ngram(x[:4], tok[:4], state=st_s, **w)
    st_n = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st_s.items() if k in ("toks", "conv")}
    be.ple_ngram(x[4:4 + m], tok[4:4 + m], state=st_s, **w)
    st_n["_tap_ok"] = 1
    SI.tap_rows({"p": st_n}, 4, 4 + T, [4 + m])
    be.ple_ngram(x[4:], tok[4:], state=st_n, **w)
    v = SI._tapped(st_n, 4 + m)
    assert v["toks"].tolist() == st_s["toks"][-len(v["toks"]):].tolist() and len(v["toks"]) == w["ngram_size"] - 1
    torch.testing.assert_close(v["conv"], st_s["conv"], rtol=0, atol=1e-6)   # conv rows = a projection: CPU GEMM rounding follows the call's row count (1 ulp)


def test_engine_cuts_on_the_tap_grain(monkeypatch):
    from kyojin_core.server import batch_engine as BE
    eng = types.SimpleNamespace(nslots=1, _pc_needs_snapshot=lambda: True, _tap_grain=lambda: 64)
    eng._align_cuts = lambda c: BE.BatchGraphEngine._align_cuts(eng, c)
    from kyojin_core.engine import sched
    monkeypatch.setattr(sched, "pc_keep", lambda: 4)
    assert BE.BatchGraphEngine._cuts(eng, list(range(5000)), (40, 1000, 4097)) == (960, 4096)
    eng._tap_grain = lambda: 1
    assert BE.BatchGraphEngine._cuts(eng, list(range(5000)), (40, 1000)) == (40, 1000)


def test_engine_slices_stop_at_cuts_off_the_grain():
    from kyojin_core.server import batch_engine as BE
    E = BE.BatchGraphEngine
    eng = types.SimpleNamespace(_marks_free=lambda: True, _tap_grain=lambda: 64, _tap_reach=lambda: None,
                                _slot_cuts=lambda sl, a, b: [c for c in (128, 200, 320) if c > a and (b is None or c < b)])
    sl = types.SimpleNamespace(off=0)
    assert E._next_cut(eng, sl) == 200 and E._sub_cuts(eng, sl, 0, 200) == [128]      # 128 rows in: tapped; 200: the slice stops there
    sl.off = 200
    assert E._next_cut(eng, sl) == 320 and E._sub_cuts(eng, sl, 200, 320) == []
    eng._tap_grain = lambda: 1                                         # rewinds anywhere: no stop, every cut followed in pieces
    assert E._next_cut(eng, types.SimpleNamespace(off=0)) == 0 and E._sub_cuts(eng, sl, 0, 400) == [128, 200, 320]


@pytest.mark.parametrize("m", [3, 8, 13])
def test_kpool_indexer_tap_equals_the_split(tap_on, m):
    be, g = TR.TorchRef("cpu"), torch.Generator().manual_seed(9)
    d, D, H, K, Dq, T = 8, 16, 2, 4, 6, 19
    r = lambda *s: torch.randn(*s, generator=g) * 0.3                  # noqa: E731
    w = dict(attn_k=r(d, D), gate=r(d, D), attn_q_b=r(H * d, Dq), proj=r(H, D), k_norm=torch.rand(d, generator=g) + .5, k_norm_bias=r(d), ape=r(K, d))
    kw = dict(n_head=H, head_dim=d, top_k=8, kpool=K, select_tail=True, rope_dim=0, rope_base=1e4, eps=1e-6, **w)
    x, qa = torch.randn(T + 3, D, generator=g), torch.randn(T + 3, Dq, generator=g)
    st_s = {}
    be.kpool_indexer(x[:3], qa[:3], state=st_s, **kw)
    st_n = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st_s.items()}
    be.kpool_indexer(x[3:3 + m], qa[3:3 + m], state=st_s, **kw)
    st_n["_tap_ok"] = 1
    SI.tap_rows({"k": st_n}, 3, 3 + T, [3 + m])
    be.kpool_indexer(x[3:], qa[3:], state=st_n, **kw)
    v = SI._tapped(st_n, 3 + m)
    n_s, gb_s, ib_s, pk_s = SI._kind_of(st_s).prefix_snapshot(st_s)
    n_n, gb_n, ib_n, pk_n = SI._kind_of(v).prefix_snapshot(v)
    rem = n_s % K
    assert n_s == n_n == 3 + m
    torch.testing.assert_close(pk_s, pk_n, rtol=0, atol=1e-6)              # CPU GEMM rounding follows the call's row count (1 ulp)
    torch.testing.assert_close(gb_s[:rem], gb_n[:rem], rtol=0, atol=1e-6)
    torch.testing.assert_close(ib_s[:rem], ib_n[:rem], rtol=0, atol=1e-6)


@pytest.mark.parametrize("hip,dev,want", [("6.4", "cuda:0", True), ("6.4", torch.device("cuda", 0), True), ("6.4", "cpu", False),
                                          (None, "cuda:0", False), (None, "cpu", False)])
def test_tap_device_follows_the_build_profile(monkeypatch, hip, dev, want):
    """taps inside the forward only on a ROCm accelerator device (caps.state_taps), never on a CUDA build or a host device"""
    monkeypatch.setattr(torch.version, "hip", hip)
    assert SI.tap_device(dev) is want


@pytest.mark.parametrize("hip", ["6.4", None])
def test_blocks_of_counters_hand_over_marks_on_every_accelerator(monkeypatch, hip):
    """one block that refuses splits every prompt of the pool at its marks: 8 prompts of 211 rows with a mark 4 rows before the end were read in two passes on CUDA"""
    monkeypatch.setattr(torch.version, "hip", hip)
    assert SI.block_taps("cuda:0") and not SI.block_taps("cpu") and not SI.block_taps(None)


def test_only_the_recurrent_stage_is_cut_at_marks(monkeypatch):
    """kernels that write no state inside a call: the rows run in pieces ending at the marks, the state is saved after each, the rest of the request waits for the
    next call; one row, or kernels that write their own marks, are never cut"""
    from kyojin_core.graph import rec_rows as R
    seen, own = [], [False]

    def rows(be, p, state, *, dk, dv, y16=False):
        seen.append(p[0].shape[0])
        state["S"], state["hist"] = state.get("S", torch.zeros(1)) + p[0].sum(), p[0][-1:]
        return p[0]
    monkeypatch.setattr(R, "_delta_rows", rows)
    be = types.SimpleNamespace(OPS=types.SimpleNamespace(concat=torch.cat), delta_kernels=lambda *a: 1, chunk_marks=lambda *a: own[0])
    x = torch.arange(1., 21.)[:, None]
    go = lambda st, a, b: R.delta_rows(be, (x[a:b], x[a:b], x[a:b], x[a:b]), st, dk=4, dv=4)
    st = {}
    go(st, 0, 4)
    assert st["_tap_ok"] == 1 and seen == [4]
    SI.tap_rows({"r": st}, 4, 20, (7, 12, 15))
    seen.clear()
    assert torch.equal(torch.cat([go(st, 4, 12), go(st, 12, 20)]), x[4:20])
    assert seen == [3, 5, 3, 5] and {m: v["S"].item() for m, v in st["_at"].items()} == {m: x[:m].sum().item() for m in (7, 12, 15)}
    seen.clear()
    go(st, 0, 1)
    own[0], st = True, {}
    go(st, 0, 9)
    assert seen == [1, 9] and "_tap_ok" not in st


def _ring_backend():
    from kyojin_core.graph.device_blocks import RingShortConv

    class Be(RingShortConv):
        xp = torch
        _ref_call = staticmethod(lambda name, *a, **k: getattr(TR.TorchRef("cpu"), name)(*a, **k))
    return Be()


@pytest.mark.parametrize("a,T,m", [(0, 40, 21), (0, 40, 2), (5, 30, 6), (14, 25, 17), (30, 20, 49), (3, 9, 11), (0, 14, 13)])
def test_conv_ring_mark_inside_a_slice_equals_the_split(a, T, m):
    """a mark inside a prompt slice: the ring copied at it (far from the end of the slice) or read back from the slot (near it) continues as the ring of a prefill
    that stopped there, for every stream of the state"""
    be, g = _ring_backend(), torch.Generator().manual_seed(3)
    C, k = 6, 4
    x, taps = torch.randn(80, 2 * C, generator=g), [torch.randn(C, k, generator=g) for _ in range(2)]

    def run(st, lo, hi):
        return torch.cat([be.short_conv(x[lo:hi, i * C:(i + 1) * C], k=k, channels=C, dynamic=False, off=i * C, heads=1, taps=taps[i], state=st) for i in (0, 1)], 1)
    mk = lambda: {"spec": {"kind": "conv", "channels": 2 * C, "k": k}}     # noqa: E731
    split, whole = mk(), mk()
    for st in (split, whole):
        if a:
            run(st, 0, a)
    run(split, a, m)
    want = run(split, m, a + T)
    if not a:
        whole["_tap_ok"] = 1                                           # a fresh lane: learned from another session (_learn_taps)
    SI.tap_rows({"c": whole}, a, a + T, [m])
    assert ("_tap_req" in whole) == (not a or a + T - m > 13)
    out = run(whole, a, a + T)
    assert torch.equal(out[m - a:], want)
    assert SI.taps_ready({"c": whole}, m) and SI.tapped_where_past({"c": whole}, m, a + T)
    snap = SI._snap_slot(SI._tapped(whole, m))
    run(whole, a + T, 80)                                              # the session moves on: the mark does not
    back = mk()
    run(back, 0, 9)
    assert SI._put_slot(back, snap)
    assert torch.equal(run(back, m, a + T), want)


def test_conv_ring_mark_out_of_reach_is_refused():
    be = _ring_backend()
    st = {"spec": {"kind": "conv", "channels": 6, "k": 4}}
    be.short_conv(torch.randn(40, 6), k=4, channels=6, dynamic=False, off=0, heads=1, taps=torch.randn(6, 4), state=st)
    assert SI.tapped_where_past({"c": st}, 27, 40) and not SI.tapped_where_past({"c": st}, 26, 40)


@pytest.mark.parametrize("m", [1, 2, 9])
def test_gated_conv_tap_equals_the_split(m):
    from kyojin_core.backends import torch_mixers as MX
    be, g = TR.TorchRef("cpu"), torch.Generator().manual_seed(4)
    D, k, T = 8, 3, 12
    w = dict(k=k, in_proj=torch.randn(3 * D, D, generator=g), conv=torch.randn(D, k, generator=g), out_proj=torch.randn(D, D, generator=g))
    x = torch.randn(T + 4, D, generator=g)
    spec = {"kind": "conv", "conv_k": k}
    split, whole = {"spec": spec}, {"spec": spec}
    for st in (split, whole):
        MX.gated_short_conv(be, x[:4], state=st, **w)
    MX.gated_short_conv(be, x[4:4 + m], state=split, **w)
    SI.tap_rows({"c": whole}, 4, 4 + T, [4 + m])
    MX.gated_short_conv(be, x[4:], state=whole, **w)
    snap = SI._snap_slot(SI._tapped(whole, 4 + m))
    assert not {"_at", "_tap_rows", "_tap_req"} & set(snap[2])
    torch.testing.assert_close(snap[2]["conv"], split["conv"], rtol=0, atol=1e-5)      # a projection: CPU GEMM rounding follows the call's row count


def test_window_ring_reads_a_mark_back_within_its_slack():
    """a sliding-window ring (1024 rows beside its window) does not split a prompt at its marks: the slice is bounded so that it ends within the slack"""
    import types

    from kyojin_core.engine.scheduler import PrefillCuts
    ring = {"kk": torch.zeros(1, 2048, 1), "vv": torch.zeros(1, 2048, 1), "n": 900, "_ring": 2048, "_ring_win": 1024, "spec": {"kind": "static_kv", "window": 1024}}
    tight = {**ring, "_ring_win": 2040}
    assert SI.prefix_taps_at({"k": ring}) is True and SI.prefix_taps_at({"k": tight}) is False
    assert SI.tap_reach({"k": ring}) == 1024 - SI.RING_MARGIN and SI.tap_reach({"k": {"n": 3}}) is None
    assert SI.tapped_where_past({"k": {**ring, "n": 1900}}, 900, 1900) and not SI.tapped_where_past({"k": {**ring, "n": 1950}}, 900, 1950)

    def stop(n, cuts, off=0, reach=1008, grain=1):
        h = PrefillCuts()
        h._marks_free, h._tap_grain, h._tap_reach, h._feed = lambda: True, lambda: grain, lambda: reach, lambda s: s.ids
        h._cut_points = lambda ln: cuts
        return h._next_cut(types.SimpleNamespace(off=off, s=types.SimpleNamespace(ids=range(n))))
    assert stop(175, (46, 174)) == 0                                   # a short prompt: one slice
    assert stop(1900, (46, 700, 1899)) == 700                          # 46 is still held at 700, not at the prompt's end
    assert stop(1900, (46, 700, 1899), off=700) == 0
    assert stop(1900, (46, 1899)) == 46 and stop(1900, (46, 1899), reach=None) == 0
    assert stop(1900, ()) == 0 and stop(1900, (64, 700), grain=64) == 700
