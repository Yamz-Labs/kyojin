"""The in-place append of N sessions (ext/mlx/append_rows, kv/own_rows) == the functional update, bit for bit, whoever shares the buffers."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal")

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.ext.mlx import append_rows as AR  # noqa: E402
from kyojin_core.graph.mla_state import FixedMlaKV  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.kv import own_rows as OR  # noqa: E402

CAP, NKV, HD, D = 40, 2, 16, 24


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def bits(a):
    return np.array(a.view(mx.uint16) if a.dtype in (mx.bfloat16, mx.float16) else a)


def lane(seed, dt):
    mx.random.seed(seed)
    st = FixedMlaKV(CAP)
    st.update(k=mx.random.normal((1, NKV, CAP, HD)).astype(dt), v=mx.random.normal((1, NKV, CAP, HD)).astype(dt), ikT=mx.random.normal((D, CAP)).astype(mx.float16))
    mx.eval(list(st.values()))
    return SimpleNamespace(ex=SimpleNamespace(state={"0": st}))


def copy(ln):
    st = FixedMlaKV(CAP)
    st.update(ln.ex.state["0"])                                  # a snapshot shares the arrays
    return SimpleNamespace(ex=SimpleNamespace(state={"0": st}))


def rows(seed, n):
    mx.random.seed(1000 + seed)
    return mx.random.normal((n, NKV * HD)), mx.random.normal((n, NKV * HD)), mx.random.normal((n, D)), mx.random.normal((n, 50)).astype(mx.float16)


class Rig:
    """a compiled step that appends, beside the functional update of the same rows"""
    def __init__(self):
        self.own, self.prog = OR.Owner(), {}

    def step(self, lanes, poss, seed):
        o, states, n = get_ops("mlx"), [ln.ex.state["0"] for ln in lanes], len(lanes)
        k, v, ik, q = rows(seed, n)
        want = [{m: mx.array(np.array(st[m].astype(mx.float32))).astype(st[m].dtype) for m in OR.AXES} for st in states]
        for r, (w, p) in enumerate(zip(want, poss)):
            w["k"][0, :, p] = k[r].reshape(NKV, HD).astype(w["k"].dtype)
            w["v"][0, :, p] = v[r].reshape(NKV, HD).astype(w["v"].dtype)
            w["ikT"][:, p] = ik[r].astype(mx.float16)
        mx.eval(want)
        self.own.take(BD.XP, lanes, poss)
        key = tuple(id(st) for st in states)
        if key not in self.prog:
            def fn(k, v, ik, q, at):
                with OR.writing():
                    q = OR.append(o, states, ("k", "v"), (k, v), at, q)
                    return OR.append(o, states, ("ikT",), (ik,), at, q)
            self.prog[key] = mx.compile(fn, inputs=states, outputs=states)
        out = self.prog[key](k, v, ik, q, mx.array(poss, dtype=mx.int32))
        mx.eval(out, states)
        self.own.wrote(lanes, poss)
        assert (bits(out) == bits(q)).all()
        for st, w in zip(states, want):
            for m in OR.AXES:
                assert (bits(st[m]) == bits(w[m])).all(), m


@pytest.mark.parametrize("n", [1, 2, 8, 15])
@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
def test_equals_the_functional_update(n, dt):
    lanes, rig = [lane(i, dt) for i in range(n)], Rig()
    for t in range(4):
        rig.step(lanes, [5 + 2 * i + t for i in range(n)], t)


def test_a_shared_buffer_is_never_written():
    a, b, rig = lane(0, mx.bfloat16), lane(1, mx.bfloat16), Rig()
    rig.step([a, b], [10, 12], 0)
    snap = copy(a)
    held = {m: bits(x).copy() for m, x in snap.ex.state["0"].items()}
    twin = copy(snap)                                            # two sessions from one snapshot, at the same position
    rig.step([a, b], [11, 13], 1)                                # past the snapshot's rows
    rig.step([a, twin], [12, 11], 2)
    rig.step([a, b], [6, 14], 3)                                 # a rewind behind the snapshot's end
    ax = {"k": 2, "v": 2, "ikT": 1}
    for m, x in snap.ex.state["0"].items():                      # the 11 rows the snapshot holds
        assert (np.take(bits(x), range(11), ax[m]) == np.take(held[m], range(11), ax[m])).all(), m


def test_the_second_step_copies_nothing():
    lanes, rig = [lane(i, mx.bfloat16) for i in range(2)], Rig()
    rig.step(lanes, [3, 4], 0)
    before = [id(x) for ln in lanes for x in ln.ex.state["0"].values()]
    rig.own.take(BD.XP, lanes, [4, 5])
    assert before == [id(x) for ln in lanes for x in ln.ex.state["0"].values()]
    rig.own.take(BD.XP, lanes, [3, 5])                           # a row already written: taken again
    after = [id(x) for ln in lanes for x in ln.ex.state["0"].values()]
    assert all(x != y for x, y in zip(before[:3], after[:3])) and before[3:] == after[3:]


def test_only_a_trace_that_owns_its_buffers_writes_in_place():
    st = lane(0, mx.bfloat16).ex.state["0"]
    k, v, _, q = rows(0, 1)
    assert OR.append(get_ops("mlx"), [st], ("k", "v"), (k, v), mx.array([1]), q) is None
    with OR.writing():
        assert OR.append(get_ops("mlx"), [{}], ("k", "v"), (k, v), mx.array([1]), q) is None
        assert OR.append(SimpleNamespace(), [st], ("k", "v"), (k, v), mx.array([1]), q) is None


def test_argument_limit():
    from kyojin_core.ext.mlx import msattn
    for s in (1, 2, 3):
        fixed = 3 + s + (s if s <= AR.STRIDED else 0)                                # positions, q in, q out, the sources, the strides of a few
        assert fixed + s * AR.slots(s) <= AR.BUFFERS < fixed + s * (AR.slots(s) + 1)
    assert AR.slots(2) >= msattn.MS_SLOTS                                             # the key / value rows of as many sessions as one attention launch reads


@pytest.mark.parametrize("n,M", [(1, 4), (3, 2)])
def test_slices_of_one_product_are_written_and_q_comes_back_in_the_order_of_the_heads(n, M):
    H, R = 4, n * M
    mx.random.seed(8)
    qkv = mx.random.normal((R, (H + 2 * NKV) * HD)).astype(mx.float16)
    cut = [0, H * HD, (H + NKV) * HD, (H + 2 * NKV) * HD]
    q, k, v = (qkv[:, a:b] for a, b in zip(cut, cut[1:]))
    make = lambda: [mx.zeros((1, NKV, 32, HD), dtype=mx.float16) + 0 for _ in range(n)]
    bufs = [make(), make()]
    mx.eval(bufs, qkv)
    at = mx.array([3 + 5 * s + j for s in range(n) for j in range(M)], dtype=mx.int32)
    y = AR.append_rows([k, v], bufs, [2, 2], at, q, H)
    mx.eval(y)
    assert mx.array_equal(y, q.reshape(n, M, H, HD).transpose(0, 2, 1, 3)).item()
    for bs, x in zip(bufs, (k, v)):
        for s, b in enumerate(bs):
            assert mx.array_equal(b[0, :, 3 + 5 * s:3 + 5 * s + M], x[s * M:(s + 1) * M].reshape(M, NKV, HD).transpose(1, 0, 2)).item()


def test_a_one_row_attention_step_of_one_sequence_writes_in_place_and_a_snapshot_keeps_its_rows():
    from kyojin_core.backend import get_backend
    import kyojin_core.backends.mlx  # noqa: F401
    be, H = get_backend("mlx"), 4
    kw = dict(n_head=H, n_kv=NKV, head_dim=HD, window=0)
    mx.random.seed(3)
    x = [tuple(mx.random.normal((1, n * HD)).astype(mx.float16) for n in (H, NKV, NKV)) for _ in range(3)]
    out = {}
    for own in (False, True):
        ln = lane(5, mx.float16)
        owner, snap, ys = OR.Owner(), None, []
        for i, (q, k, v) in enumerate(x + x[1:2]):
            p = 20 + (i if i < 3 else 1)
            if i == 1:
                snap = dict(ln.ex.state["0"])
            if i == 3:
                ln.ex.state["0"].update(snap)                 # back to the rows held before step 1
            if own:
                owner.take(BD.XP, [ln], [p])
            with OR.writing(own):
                ys.append(be.attn_gqa(q, k, v, mx.array([p], dtype=mx.int32), state=ln.ex.state["0"], **kw))
            mx.eval(ys[-1], list(ln.ex.state["0"].values()))
            if own:
                owner.wrote([ln], [p])
        out[own] = ys, ln.ex.state["0"]
    (a, sa), (b, sb) = out[False], out[True]
    assert all(np.array_equal(bits(u), bits(w)) for u, w in zip(a, b)) and np.array_equal(bits(b[1]), bits(b[3]))
    assert all(np.array_equal(bits(sa[n][:, :, :22]), bits(sb[n][:, :, :22])) for n in ("k", "v"))


def test_a_buffer_of_another_layout_or_without_the_row_is_not_touched():
    ln = lane(6, mx.float16)
    st = ln.ex.state["0"]
    cap = st["k"].shape[2]
    before = {n: st[n] for n in ("k", "v")}
    OR.Owner().take(BD.XP, [ln], [cap + 3])
    assert all(st[n] is before[n] for n in before)
    for n in before:
        st[n] = before[n] = mx.ones((cap, 2, 16))                  # [rows, heads, dim]: axis 2 is not the row axis
    OR.Owner().take(BD.XP, [ln], [6])
    assert all(st[n] is before[n] for n in before)


def test_a_row_that_holds_several_positions_is_taken_again_only_behind_its_open_group():
    class Blocks(dict):
        fixed, appends = True, {"blk": (0, 4)}
    st = Blocks(blk=mx.random.normal((16, D)))
    mx.eval(st["blk"])
    ln, own, o = SimpleNamespace(ex=SimpleNamespace(state={"0": st})), OR.Owner(), get_ops("mlx")
    assert OR.layout(st, "k") is None
    snap, held = None, None
    for p in (9, 10, 11, 12, 13, 10):
        if p == 10 and snap is None:
            snap = st["blk"]
            held = bits(snap).copy()
        if p == 10 and st["blk"] is not snap:
            st["blk"] = snap                                     # back to the rows held in the middle of block 2
        want, x = bits(st["blk"]).copy(), mx.random.normal((1, D))
        want[p // 4] = bits(x)[0]
        own.take(BD.XP, [ln], [p])
        with OR.writing():
            assert OR.append(o, [st], ("blk",), (x,), mx.array([p // 4]), mx.array([p])) is not None
        mx.eval(st["blk"])
        own.wrote([ln], [p])
        assert (bits(st["blk"]) == want).all()
        if snap is not None:
            assert (bits(snap)[:2] == held[:2]).all()            # the blocks complete at the snapshot


@pytest.mark.parametrize("n", [1, 3, 8])
def test_the_block_keys_of_n_sessions_are_written_in_place_with_the_bits_of_the_functional_update(n, monkeypatch):
    from kyojin_core.backends.mlx_hc_qsa_ple import FixedQsaState, HcQsaPleBlocks
    H, hd, r, W, r0 = 4, 64, 16, 32, np.random.default_rng(5)
    g = lambda *s: mx.array((r0.standard_normal(s) * 0.3).astype(np.float32))
    be, kw = HcQsaPleBlocks(), dict(n_head=H, head_dim=hd, budget=32, compress_ratio=r, rope_dim=32, rope_base=10000.0, eps=1e-6,
                                    qk=g(W, (H + 1) * hd), q_norm=g(H, hd), k_norm=g(hd))
    be.linear = lambda x, weight: x @ weight
    one, many = [[FixedQsaState(256, s) for _ in range(n)] for s in ({}, {"kind": "qsa", "block": r})]
    at = [40 + 9 * i for i in range(n)]
    for i, p in enumerate(at):
        x = g(p, W)
        for sts in (one, many):
            be.qsa_indexer(x, mx.arange(p, dtype=mx.int32), state=sts[i], **kw)
    lanes, own, wrote, append = [SimpleNamespace(ex=SimpleNamespace(state={"0": s})) for s in many], OR.Owner(), [], OR.append
    monkeypatch.setattr(OR, "append", lambda *a: wrote.append(append(*a)) or wrote[-1])

    def program(states):
        def fn(x, pos):
            with OR.writing():
                out = [be.qsa_indexer(x, pos, state=states[0], **kw)] if n == 1 else be.qsa_indexer_batch(x, pos, states=states, rows=1, **kw)
            return [a.top_b for a in out]
        return mx.compile(fn, inputs=states, outputs=states)
    f, h = program(one), program(many)
    for i in range(20):                                               # over the end of a block
        x, pos = g(n, W), mx.array(at, dtype=mx.int32)
        own.take(BD.XP, lanes, at)
        a, b = f(x, pos), h(x, pos)
        mx.eval(a, b, one, many)
        own.wrote(lanes, at)
        assert all((np.array(u) == np.array(v)).all() for u, v in zip(a, b))
        assert all((bits(s[m]) == bits(t[m])).all() for s, t in zip(one, many) for m in ("blk_k", "tail_k"))
        at = [p + 1 for p in at]
    assert [w is not None for w in wrote] == [False, True]            # each program is traced once: only the states that say so are written in place


@pytest.mark.parametrize("n,window", [(1, 0), (2, 0), (4, 0), (4, 12), (17, 0)])
def test_the_rows_of_a_verify_pass_go_in_one_launch_and_the_rejected_ones_are_given_back(n, window):
    """three passes of 4 rows a session, each rewound to its first rows, against the functional loop: same outputs, same kept rows, no buffer taken twice,
    and a snapshot made between two passes keeps its rows"""
    from kyojin_core.backend import get_backend
    import kyojin_core.backends.mlx  # noqa: F401
    be, H, M, keep = get_backend("mlx"), 4, 4, [2, 4, 1]
    kw = dict(n_head=H, n_kv=NKV, head_dim=HD, window=window, rows=M)
    mx.random.seed(4)
    x = [tuple(mx.random.normal((n * M, h * HD)).astype(mx.float16) for h in (H, NKV, NKV)) for _ in keep]
    out = {}
    for own in (False, True):
        lanes, owner, ys, snap = [lane(20 + i, mx.float16) for i in range(n)], OR.Owner(), [], None
        states, poss = [ln.ex.state["0"] for ln in lanes], [14 + i % 5 for i in range(n)]
        for t, (q, k, v) in enumerate(x):
            pos = mx.array([p + j for p in poss for j in range(M)], dtype=mx.int32)
            if own:
                held = [id(st["k"]) for st in states]
                owner.take(BD.XP, lanes, poss)
                assert t == 0 or held == [id(st["k"]) for st in states]
            with OR.writing(own):
                y = be.attn_gqa_batch(q, k, v, pos, states=states, **kw)
                assert (y is not None) == own
                if y is None:
                    y = mx.concatenate([be.attn_gqa(q[r * M:(r + 1) * M], k[r * M:(r + 1) * M], v[r * M:(r + 1) * M], pos[r * M:(r + 1) * M], state=st,
                                                    **{a: b for a, b in kw.items() if a != "rows"}) for r, st in enumerate(states)])
            mx.eval(y, [list(st.values()) for st in states])
            ys.append(y)
            if own:
                owner.wrote(lanes, poss, M)
                for st in states:
                    OR.kept({"0": st}, keep[t])
            poss = [p + keep[t] for p in poss]
            if t == 0:
                snap, end = [(dict(st), bits(st["k"]).copy()) for st in states], list(poss)
        out[own] = ys, [np.array(st[m][:, :, :p]).copy() for st, p in zip(states, poss) for m in ("k", "v")]
        assert all(np.array_equal(bits(s["k"])[:, :, :e], was[:, :, :e]) for (s, was), e in zip(snap, end))
    for a, b in zip(out[False][0], out[True][0]):
        assert np.array_equal(bits(a), bits(b))
    assert all(np.array_equal(a, b) for a, b in zip(out[False][1], out[True][1]))


def test_rows_given_back_once_only():
    lanes, own = [lane(0, mx.float16)], OR.Owner()
    st = lanes[0].ex.state
    own.take(BD.XP, lanes, [10])
    own.wrote(lanes, [10], 4)
    OR.kept(st, 3)
    OR.kept(st, 1)                                               # a second move back: somebody may hold rows 11 and 12 by now
    was = st["0"]["k"]
    own.take(BD.XP, lanes, [13])
    assert st["0"]["k"] is was
    own.take(BD.XP, lanes, [11])
    assert st["0"]["k"] is not was
