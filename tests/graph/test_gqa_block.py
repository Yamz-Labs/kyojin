"""graph/gqa_block: the shared GQA composition on the mlx and torch OpTables == a plain numpy reference (fixed, growing and static stores, sliding
window, tree mask, multi-session step), and the module stays framework-free."""
import ast
import inspect

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_static_store as SS  # noqa: E402
from kyojin_core.graph import gqa_block as GB  # noqa: E402
from kyojin_core.graph import gqa_block as QB  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

NH, NKV, HD = 4, 2, 16


def _qkv(seed, T):
    r = np.random.default_rng(seed)
    return tuple(r.standard_normal((T, n * HD)).astype(np.float32) * 0.5 for n in (NH, NKV, NKV))


def _ref(q, k, v, off, window):
    """rows q at positions off .. over all keys k / v (rows 0 ..): causal, last `window` keys"""
    T, S = q.shape[0], k.shape[0]
    qh, kh, vh = q.reshape(T, NH, HD), k.reshape(S, NKV, HD), v.reshape(S, NKV, HD)
    out = np.zeros((T, NH, HD))
    for t in range(T):
        hi, lo = off + t + 1, max(0, off + t + 1 - window) if window else 0
        for h in range(NH):
            s = kh[lo:hi, h // (NH // NKV)] @ qh[t, h] / np.sqrt(HD)
            w = np.exp(s - s.max())
            out[t, h] = (w / w.sum()) @ vh[lo:hi, h // (NH // NKV)]
    return out.reshape(T, -1)


def test_module_is_framework_free():
    roots = set()
    for n in ast.walk(ast.parse(inspect.getsource(QB))):
        if isinstance(n, ast.Import):
            roots |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            roots.add(n.module.split(".")[0])
        elif isinstance(n, ast.Name):
            assert n.id not in ("mx", "torch", "triton", "tl")
    assert not roots & {"mlx", "torch", "triton"}


@pytest.mark.parametrize("window", [0, 6])
@pytest.mark.parametrize("kind", ["fixed", "growing"])
def test_mlx_stores_match_the_reference(kind, window):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks
    from kyojin_core.backends.mlx_mla import FixedMlaKV, MlaKV
    be, st = object.__new__(GqaGdnBlocks), FixedMlaKV(64) if kind == "fixed" else MlaKV()
    past, off = [np.zeros((0, NKV * HD), np.float32)] * 2, 0
    for seed, T in enumerate((12, 1, 4, 11)):
        q, k, v = _qkv(seed, T)
        past = [np.concatenate([past[0], k]), np.concatenate([past[1], v])]
        y = be.attn_gqa(mx.array(q), mx.array(k), mx.array(v), mx.arange(off, off + T), n_head=NH, n_kv=NKV, head_dim=HD, window=window, state=st)
        np.testing.assert_allclose(np.array(y), _ref(q, *past, off, window), atol=2e-3)
        off += T


def test_torch_static_store_matches_the_reference():
    class Be:
        fused_ok = staticmethod(lambda x: False)
        gqa_ops, gqa_static_kern = get_ops("torch"), SS.StaticKern
    state, past, off = {}, [np.zeros((0, NKV * HD), np.float32)] * 2, 0
    for seed, T in enumerate((12, 1, 4, 11)):
        q, k, v = _qkv(seed, T)
        past = [np.concatenate([past[0], k]), np.concatenate([past[1], v])]
        y = GB.attn_gqa_static(Be(), *(torch.from_numpy(x) for x in (q, k, v)), torch.arange(off, off + T), n_head=NH, n_kv=NKV, head_dim=HD,
                               state=state)
        np.testing.assert_allclose(y.numpy(), _ref(q, *past, off, 0), atol=2e-2)
        off += T


class _Kern:
    """no score kernel: the composition's own dense reference runs"""
    fused, scale, window = False, HD ** -0.5, 0
    group, min_keys = 2, 1
    out = staticmethod(lambda y, q: y)
    causal_ok = staticmethod(lambda T, off: True)
    quantized = staticmethod(lambda st: False)
    sessions_ready = staticmethod(lambda *a: True)
    rows = staticmethod(lambda st, cap: st.live)


@pytest.mark.parametrize("window", [0, 6])
def test_torch_dense_prompt_matches_the_reference(window):
    o = get_ops("torch")
    q, k, v = _qkv(7, 12)
    pk, pv = _qkv(8, 9)[1:]
    K, V = np.concatenate([pk, k]), np.concatenate([pv, v])
    heads = lambda x, n: QB.split(o, torch.from_numpy(x), n, HD)
    y = QB.join(o, _Kern(), QB.attend_prompt(o, _Kern(), heads(q, NH), heads(K, NKV), heads(V, NKV), 9, window), torch.from_numpy(q))
    np.testing.assert_allclose(y.numpy(), _ref(q, K, V, 9, window), atol=1e-4)


class _State(dict):
    fixed = True

    def __init__(self, live):
        super().__init__()
        self.cap, self.live = 32, live


def test_torch_session_step_matches_the_reference():
    """the multi-session body on the torch OpTable, with per-session reference kernels standing in for the fused launch"""
    N, n0, o = 3, 8, get_ops("torch")

    class Kern(_Kern):
        def len_sessions(self, q, ks, vs, lens, window=0):
            return torch.cat([QB.dense(o, q[i:i + 1], ks[i], vs[i], torch.arange(ks[i].shape[2])[None] < lens[i], self.scale) for i in range(len(ks))])

    past = [_qkv(20 + i, n0)[1:] for i in range(N)]
    states = []
    for k, v in past:
        st = _State(32)
        st["k"], st["v"] = (torch.zeros(1, NKV, 32, HD), torch.zeros(1, NKV, 32, HD))
        for name, x in (("k", k), ("v", v)):
            st[name][:, :, :n0] = QB.split(o, torch.from_numpy(x), NKV, HD)
        states.append(st)
    q, k, v = _qkv(30, N)
    y = QB.session_step(o, Kern(), *(torch.from_numpy(x) for x in (q, k, v)), torch.full((N,), n0), n_head=NH, n_kv=NKV, head_dim=HD, window=0,
                        states=states, rows=1)
    for i, (pk, pv) in enumerate(past):
        want = _ref(q[i:i + 1], np.concatenate([pk, k[i:i + 1]]), np.concatenate([pv, v[i:i + 1]]), n0, 0)
        np.testing.assert_allclose(y[i:i + 1].numpy(), want, atol=1e-4)


class _Sessions(_Kern):
    """reference kernels of a session step on torch; `read` = (sessions, common keys) of each launch over common keys"""
    def __init__(self, takes=True):
        self.takes, self.read = takes, []

    def _row(self, q, K, V):
        return QB.dense(get_ops("torch"), q, K, V, torch.ones(1, K.shape[2], dtype=torch.bool), self.scale)

    def len_sessions(self, q, ks, vs, lens, window=0):
        return torch.cat([self._row(q[i:i + 1], ks[i][:, :, :int(lens[i])], vs[i][:, :, :int(lens[i])]) for i in range(len(ks))])

    def shared_sessions(self, q, ks, vs, lens, n, live):
        if not self.takes:
            return None
        self.read.append((len(ks), n))
        both = lambda xs, i: torch.cat([xs[0][:, :, :n], xs[i][:, :, n:int(lens[i])]], 2)  # noqa: E731
        return torch.cat([self._row(q[i:i + 1], both(ks, i), both(vs, i)) for i in range(len(ks))])


def _shared_step(docs, tails, groups, takes=True, n0=8, spoil=True):
    """a step of sessions that hold the n0 rows of document docs[i], then tails[i] rows of their own -> (outputs, reference, kernels, record). spoil: the
    common rows are NaN in every store of a group but its first one, so a second read of them would show"""
    from kyojin_core.kv import shared_rows as SR
    o, N, kern = get_ops("torch"), len(docs), _Sessions(takes)
    past = [tuple(np.concatenate([a, b]) for a, b in zip(_qkv(40 + d, n0)[1:], _qkv(60 + i, t)[1:])) for i, (d, t) in enumerate(zip(docs, tails))]
    states = []
    for kv in past:
        st = _State(32)
        for name, x in zip("kv", kv):
            st[name] = torch.zeros(1, NKV, 32, HD)
            st[name][:, :, :len(x)] = QB.split(o, torch.from_numpy(x), NKV, HD)
        states.append(st)
    for ix, n in groups if spoil else ():
        for i in ix[1:]:
            states[i]["k"][:, :, :n] = states[i]["v"][:, :, :n] = float("nan")
    q, k, v = _qkv(30, N)
    with SR.reading(SR.Groups(groups), N) as record:
        y = QB.session_step(o, kern, *(torch.from_numpy(x) for x in (q, k, v)), torch.tensor([n0 + t for t in tails]), n_head=NH, n_kv=NKV, head_dim=HD,
                            window=0, states=states, rows=1)
    want = [_ref(q[i:i + 1], np.concatenate([pk, k[i:i + 1]]), np.concatenate([pv, v[i:i + 1]]), n0 + tails[i], 0) for i, (pk, pv) in enumerate(past)]
    return y.numpy(), np.concatenate(want), kern, record


@pytest.mark.parametrize("docs, tails, groups", [
    ((0, 0, 0), (0, 0, 0), (((0, 1, 2), 8),)),                                    # all of them, no own row before this one
    ((0, 0, 0, 0), (0, 3, 11, 1), (((0, 1, 2, 3), 8),)),                          # own rows of other lengths
    ((0, 0, 0), (2, 5, 1), (((0, 1, 2), 5),)),                                    # fewer rows read together than are common
    ((0, 1, 2, 0, 1), (4, 0, 2, 1, 6), (((0, 3), 8), ((1, 4), 6))),               # two documents, lanes that alternate, one alone
    ((0, 1, 2, 3), (4, 0, 2, 1), ())])                                            # nothing in common
def test_common_rows_are_read_once_and_the_row_is_the_private_one(docs, tails, groups):
    y, want, kern, record = _shared_step(docs, tails, groups)
    np.testing.assert_allclose(y, want, atol=1e-4)
    assert kern.read == [(len(ix), n) for ix, n in groups] and record.used == bool(groups)


def test_kernels_that_refuse_a_group_leave_every_lane_private():
    y, want, kern, record = _shared_step((0, 0), (1, 2), (((0, 1), 8),), takes=False, spoil=False)
    np.testing.assert_allclose(y, want, atol=1e-4)
    assert kern.read == [] and not record.used


@pytest.mark.parametrize("live", [True, False])
def test_exact_verify_rows_are_one_row_calls_eager_and_captured(live, monkeypatch):
    """a kernel set with exact_rows runs a verify pass as one one-row call a row, also while a device graph is recording (the captured pass fell to the
    multi-row store and its replays had other logits than the plain step: greedy text with drafts differed). A captured pass needs the positions on the card"""
    monkeypatch.setattr(GB.caps, "on_accel", lambda t: True)
    monkeypatch.setattr(GB.caps, "tile_width", lambda hd: 16)
    calls = []

    class Ks:
        exact_rows, row_cap = True, 64
        at = staticmethod(lambda pos, n0, need, like: pos)
        out = staticmethod(lambda y, q: y)
        one_row = staticmethod(lambda q, k, v, p, st, nh, nkv, hd: calls.append((q.shape[0], int(p[0]))) or q)

    q, k, v = (torch.from_numpy(x) for x in _qkv(1, 3))
    state = {"kk": torch.zeros(NKV, 32, HD), "n": 5}
    y = GB._decode_rows(get_ops("torch"), Ks(), q, k, v, torch.arange(5, 8), 5, live, state, NH, NKV, HD)
    assert calls == [(1, 5), (1, 6), (1, 7)] and y.shape == q.shape and state["n"] == (8 if live else 5)
    if not live:                                                  # host positions would be frozen into the graph
        assert GB._decode_rows(get_ops("torch"), Ks(), q, k, v, [5, 6, 7], 5, live, state, NH, NKV, HD) is None
