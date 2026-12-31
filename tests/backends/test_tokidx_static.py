"""Capture-safe DSA token_indexer decode (backends/tokidx_static.py, KYOJIN_HIP_GRAPH_IDX=1): same selection as the eager path, rewind, plan_graph verdict."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_ref as TR  # noqa: E402
from kyojin_core.backends import tokidx_static as TS  # noqa: E402
from kyojin_core.graph import tokidx as TI  # noqa: E402


def _static(be, x, pos, **kw):
    from kyojin_core.graph.ops import get_ops
    return TI.buffered(get_ops("torch"), lambda a, m: be.linear(a, weight=m), TS.KEYS, x, pos, **kw)


def _kw(H, d, K, seed, quant):
    g = torch.Generator().manual_seed(seed)
    D = 48
    mk = lambda *s: torch.randn(*s, generator=g)
    wq, wk, wts = mk(H * d, D) * 0.2, mk(d, D) * 0.2, mk(H, D) * 0.2
    if quant:                                    # coarse values: many equal scores and relu-0 rows
        wq, wk = (wq * 2).round() / 2, (wk * 2).round() / 2
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=torch.ones(D), q_norm_bias=torch.zeros(D), k_norm=torch.ones(d), k_norm_bias=torch.zeros(d),
              wq=wq, wk=wk, wts=wts)
    return kw, [mk(1, D) for _ in range(400)]


def _dense(a, n):
    return torch.ones(1, n, dtype=torch.bool) if a is None else (a.to_dense_mask(n) if hasattr(a, "to_dense_mask") else a)


@pytest.mark.parametrize("quant", [False, True])
@pytest.mark.parametrize("N0,K", [(5, 64), (64, 64), (200, 64), (300, 100)])
def test_static_decode_selects_the_eager_keys(quant, N0, K):
    be = TR.TorchRef("cpu")
    kw, xs = _kw(4, 16, K, 7, quant)
    st_a, st_b = {}, {}
    for i in range(N0 + 6):                       # row by row: every decode step must agree, also across the N <= top_k -> N > top_k edge
        pos = torch.tensor([i])
        a = be.token_indexer(xs[i], pos, state=st_a, **kw)
        b = _static(be, xs[i], pos, state=st_b, **kw)
        n = i + 1
        assert torch.equal(_dense(a, n), _dense(b, n)[:, :n]), i
    assert int(st_b["n"]) == N0 + 6 and st_b["ikbuf"].shape[0] >= N0 + 6


def test_prefill_then_decode_and_rewind():
    be = TR.TorchRef("cpu")
    kw, xs = _kw(4, 16, 32, 3, False)
    st = {}
    pre = torch.cat(xs[:100], 0)
    _static(be, pre, torch.arange(100), state=st, **kw)
    assert st["n"] == 100
    from kyojin_core.spec import state_iface as SI
    snap = SI.TokenIndexStatic().snapshot(st)
    for i in range(100, 104):
        _static(be, xs[i], torch.tensor([i]), state=st, **kw)
    assert SI.TokenIndexStatic().rewind(st, snap, 2) and st["n"] == 102
    st["n"] = 99                                                 # a replayed pass timed again at an earlier row left its own count
    assert SI.TokenIndexStatic().rewind(st, snap, 2) and st["n"] == 102
    assert not SI.TokenIndexStatic().rewind(st, snap, st["ikbuf"].shape[0])
    again = _static(be, xs[102], torch.tensor([102]), state=st, **kw)       # rewound: the stale row 102 is overwritten, row 103 is invisible
    fresh = {}
    _static(be, torch.cat(xs[:102], 0), torch.arange(102), state=fresh, **kw)
    ref = _static(be, xs[102], torch.tensor([102]), state=fresh, **kw)
    assert torch.equal(again.idx, ref.idx) and torch.equal(again.valid, ref.valid)


def test_attend_decode_matches_dense_softmax():
    g = torch.Generator().manual_seed(1)
    n_head, n_kv, hd, cap, p = 8, 2, 16, 64, 40
    K = torch.randn(n_kv, cap, hd, generator=g).half()
    V = torch.randn(n_kv, cap, hd, generator=g).half()
    q, kn, vn = torch.randn(1, n_head * hd, generator=g), torch.randn(1, n_kv * hd, generator=g), torch.randn(1, n_kv * hd, generator=g)
    idx = torch.tensor([[0, 3, 7, 39, 40, 41, 50, 60]])
    valid = idx <= p
    from kyojin_core.graph.qsa_allow import KeyAllow
    allow = KeyAllow(idx, valid, cap)
    out = TS.attend_decode(q, kn, vn, torch.tensor([p]), allow, K, V, n_head=n_head, n_kv=n_kv, head_dim=hd)
    keep = idx[0][valid[0]]
    ks, vs = K[:, keep].float(), V[:, keep].float()
    s = torch.einsum("hgd,hkd->hgk", q.reshape(n_kv, n_head // n_kv, hd), ks) * hd ** -0.5
    ref = torch.einsum("hgk,hkd->hgd", torch.softmax(s, -1), vs).reshape(1, -1)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.equal(K[:, p], kn.reshape(n_kv, hd).half())                # the new row landed at the device position


def _node(block, **params):
    return types.SimpleNamespace(block=block, state={"s": 1}, params=params, weights={})


class _G:
    def __init__(self, *nodes):
        self.nodes = list(nodes)

    def required_blocks(self):
        return {n.block for n in self.nodes}


def test_plan_graph_token_indexer_needs_the_flag(monkeypatch):
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend("cpu")
    be._mark_head_major = lambda g: None
    g = _G(_node("attn_gqa", head_dim=128), _node("token_indexer"))
    monkeypatch.setenv("KYOJIN_HIP_GRAPH_IDX", "0")
    be.plan_graph(g)
    assert be._graph_ok is False and be._graph_why == "node token_indexer"
    monkeypatch.setenv("KYOJIN_HIP_GRAPH_IDX", "1")
    be.plan_graph(g)
    assert be._graph_ok is True and be._graph_multi_ok is True and be._graph_why is None


def test_prefix_restore_into_a_fresh_state():
    """a clone / park target has not run a token_indexer step: prefix_restore allocates its ikbuf (was KeyError 'ikbuf' on the first parked request)"""
    from kyojin_core.spec import state_iface as SI
    be = TR.TorchRef("cpu")
    kw, xs = _kw(4, 16, 32, 5, False)
    src = {}
    for i in range(40):
        _static(be, xs[i], torch.tensor([i]), state=src, **kw)
    kind = SI.TokenIndexStatic()
    snap = kind.prefix_snapshot(src)
    dst = {}
    assert kind.prefix_restore(dst, snap)
    assert int(dst["n"]) == 40 and torch.equal(dst["ikbuf"][:40], src["ikbuf"][:40])


def test_a_mark_views_the_keys_and_a_write_below_it_gives_the_mark_its_own_rows():
    from kyojin_core.spec import state_iface as SI
    kind, st = SI.TokenIndexStatic(), {}
    TS.ensure(st, 256, 8, "cpu")
    st["ikbuf"][:100] = torch.randn(100, 8)
    st["n"] = 100
    buf, want = st["ikbuf"], st["ikbuf"][:100].clone()
    snap = kind.prefix_snapshot(st)
    assert snap["ikbuf"].data_ptr() == buf.data_ptr()                  # no copy
    st["n"] = 120
    assert kind.rewind(st, {"n": 100}, 5) and st["ikbuf"] is buf        # a rejected draft past the mark: nothing moves
    TS.ensure(st, buf.shape[0] + 1, 8, "cpu")                           # a regrow takes the mark along: the old buffer is not pinned
    assert snap["ikbuf"].data_ptr() == st["ikbuf"].data_ptr() != buf.data_ptr() and torch.equal(snap["ikbuf"], want)
    grown = st["ikbuf"]
    assert kind.prefix_restore(st, snap) and st["ikbuf"] is grown and st["n"] == 100
    assert SI.prefix_bytes({"a": ("hook", kind.name, snap)}) == 0       # a view costs nothing
    assert kind.reset(st)                                               # rows the mark views are about to be written again
    assert st["ikbuf"] is grown                                         # the session's buffer stays where it is: captured graphs read it by pointer
    st["ikbuf"].fill_(7.0)
    assert torch.equal(snap["ikbuf"], want) and SI.prefix_bytes({"a": ("hook", kind.name, snap)}) == want.numel() * want.element_size()
    other = {}
    assert kind.prefix_restore(other, snap) and other["n"] == 100 and torch.equal(other["ikbuf"][:100], want)


def test_restoring_a_shorter_mark_of_the_same_buffer_keeps_the_longer_one():
    from kyojin_core.spec import state_iface as SI
    kind, st = SI.TokenIndexStatic(), {}
    TS.ensure(st, 64, 8, "cpu")
    st["ikbuf"][:] = torch.arange(st["ikbuf"].numel(), dtype=torch.float32).reshape(st["ikbuf"].shape)
    st["n"] = 20
    short = kind.prefix_snapshot(st)
    st["n"] = 40
    long = kind.prefix_snapshot(st)
    want = long["ikbuf"].clone()
    assert kind.prefix_restore(st, short) and st["n"] == 20
    TS.append(st, torch.zeros(3, 8), 20)
    assert torch.equal(long["ikbuf"], want) and torch.equal(st["ikbuf"][:20], want[:20])


def test_a_new_conversation_on_a_marked_session_keeps_the_capture_key_and_every_mark():
    """requests one after the other on one session: the marks of each (its prompt end and an earlier turn cut, one shared with a parked copy) keep
    their rows, the capture key stays (no recapture), and the regrow of the session's buffer never re-points a mark that has its own rows"""
    from kyojin_core.spec import state_iface as SI
    from kyojin_core.engine.graph_decode_ops import state_caps
    kind, st, held = SI.TokenIndexStatic(), {"_top": 1 << 20}, []
    TS.ensure(st, 64, 8, "cpu")
    key = None
    for request in range(4):
        assert kind.reset(st) is not False and st["n"] == 0
        keys = torch.full((40, 8), float(request + 1))
        st["ikbuf"][:40] = keys
        st["n"] = 20
        cut = kind.prefix_snapshot(st)
        st["n"] = 40
        end = kind.prefix_snapshot(st)
        held.append((request, cut, end))
        key = key or state_caps({"a": st}, 1)
        assert state_caps({"a": st}, 1) == key
    assert kind.reset(st) is not False
    st["ikbuf"].fill_(-1.0)
    TS.ensure(st, st["ikbuf"].shape[0] + 1, 8, "cpu")
    for request, cut, end in held:
        assert torch.equal(cut["ikbuf"], torch.full((20, 8), float(request + 1))), request
        assert torch.equal(end["ikbuf"], torch.full((40, 8), float(request + 1))), request
    assert st["_marks"] == [] and st["_kept"] == 0


def test_the_capture_key_changes_where_the_selection_starts():
    """at most top-K keys: no selection; the step that crosses it must not replay the graph captured before"""
    from kyojin_core.backends import tokidx_static as TS
    from kyojin_core.engine.graph_decode_ops import state_caps
    st = {}
    TS.ensure(st, 40, 8, "cpu")
    assert state_caps({"a": st}) != state_caps({"a": st})               # K unknown: never replayed
    st["_top"], keys = 32, []
    for n in (30, 31, 32, 33):
        st["n"] = n
        keys.append(state_caps({"a": st}))
    assert keys[0][0][:-1] == keys[3][0][:-1] and len(set(keys)) == 3    # rows unknown: each count near the crossing on its own
    for rows in (1, 3):                                                  # rows known: one crossing, where the last new key is the first past top-K
        at = lambda n: state_caps({"a": {**st, "n": n}}, rows)
        assert at(0) == at(32 - rows) != at(33 - rows) == at(40)


def test_a_reset_that_drops_its_marks_copies_no_row(monkeypatch):
    """the single session starts a new conversation: its own marks go with the old one, a copy of their rows would be thrown away at once"""
    from types import SimpleNamespace
    from kyojin_core.graph import sessions
    from kyojin_core.server.batch_slots import BatchSlotsMixin
    from kyojin_core.spec import state_iface as SI
    clones, clone = [], torch.Tensor.clone
    for reset in ("engine", "pool"):
        st = {"_top": 1 << 20}
        TS.ensure(st, 64, 8, "cpu")
        st["n"], buf = 40, st["ikbuf"]
        sess = {"ex": SimpleNamespace(state={"a": st}), "pos": 40, "logits": None}
        sess["psnap"] = (list(range(40)), SI.snapshot_prefix(sess["ex"].state))
        monkeypatch.setattr(torch.Tensor, "clone", lambda t, *a, **k: clones.append(t.shape) or clone(t, *a, **k))
        if reset == "pool":
            sessions._reset_sess(sess)
        else:
            BatchSlotsMixin._reset_in_place(SimpleNamespace(pool=SimpleNamespace(sess={0: sess}), sid=0, prefix=SimpleNamespace(forget=lambda sid: None)))
        monkeypatch.undo()
        assert st["n"] == 0 and st["ikbuf"] is buf and "psnap" not in sess and not clones, reset
