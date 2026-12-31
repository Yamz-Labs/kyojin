"""graph/mla_forward.py + graph/mla_state.py over a numpy OpTable (no framework): growing and fixed-state routes against a direct masked-attention
reference, the query tiles, the gather fallback and the state containers."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from kyojin_core.graph import mla_forward as F
from kyojin_core.graph import mla_state as ST
from kyojin_core.graph.mla_ops import fit_cols

H, R, NOPE, VD = 2, 8, 6, 4


class NpOps:
    """numpy table; the backend kernels report "not available" so every route lands on the composed paths"""

    def __init__(self):
        self.calls = []

    def cast(self, x, dt): return x.astype(np.bool_ if dt == "bool_" else dt)
    def dtype_of(self, x): return str(x.dtype)
    def zeros(self, shape, dtype, ref=None): return np.zeros(shape, dtype)
    def zeros_like(self, x): return np.zeros_like(x)
    def arange(self, a, b): return np.arange(a, b, dtype=np.int32)
    def concat(self, xs, axis=0): return np.concatenate(list(xs), axis=axis)
    def permute(self, x, *axes): return x.transpose(*axes)
    def linear(self, x, w): return x @ w.T
    def where(self, c, a, b): return np.where(c, a, b).astype(np.float32)

    def softmax(self, x, axis=-1):
        e = np.exp(x - x.max(axis, keepdims=True))
        return e / e.sum(axis, keepdims=True)

    def slice_update(self, a, b, start, axis):
        at = int(np.asarray(start).reshape(-1)[0])
        out = a.copy()
        out[(slice(None),) * axis + (slice(at, at + b.shape[axis]),)] = b
        return out

    def absorb(self, x, w): return x @ w.swapaxes(-1, -2)
    def tile_eval(self, x): self.calls.append("tile")
    def dense_tile(self, T, H, K): return 64 if (T > 64 and K > 1024) else T
    def gpu(self): return False
    def f16_absorb(self, k_b, v_b): return False
    def select_ok(self, *a): return False
    def broadcast(self, x, shape): return np.broadcast_to(x, shape)
    def window_ids(self, T, n, window): return None
    def flash_pf(self, *a): return None
    short_rows = 8
    def prompt_kernel(self, *a): return None
    def heads_ok(self, s): return False
    def heads_window(self, s, window): return False
    def latent_rows(self, *a): return None


def _ref(q_nope, lat, k_b, v_b, window):
    """[T, H * VD]: rows are the last T of the S keys, causal (and windowed)"""
    T, S = q_nope.shape[0], lat.shape[0]
    qa = np.einsum("thn,hrn->thr", q_nope, k_b)
    sc = np.einsum("thr,sr->ths", qa, lat) * NOPE ** -0.5
    qi, kj = np.arange(S - T, S)[:, None], np.arange(S)[None, :]
    vis = (kj <= qi) & ((qi - kj < window) if window else True)
    sc = np.where(vis[:, None, :], sc, -np.inf)
    p = np.exp(sc - sc.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("ths,sr,hvr->thv", p, lat, v_b).reshape(T, -1)


def _rows(rng, n):
    return rng.standard_normal((n, H * NOPE)).astype(np.float32) * 0.3, rng.standard_normal((n, R)).astype(np.float32) * 0.3


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("window", [0, 5])
def test_prefill_then_decode_matches_reference(fixed, window):
    rng, o = np.random.default_rng(0), NpOps()
    k_b, v_b = (rng.standard_normal((H, R, NOPE)).astype(np.float32), rng.standard_normal((H, VD, R)).astype(np.float32))
    state = (type("Kv", (ST.FixedMlaKV,), {"ops": o})(64) if fixed else type("Kv", (ST.MlaKV,), {"ops": o})())
    q_all, lat_all, off = [], [], 0
    for T in (12, 1, 3):                                                     # windowed 12-row prompt: the dense route (no key lists from this table)
        q, lat = _rows(rng, T)
        lat_all.append(lat)
        # a full causal prompt takes the SDPA route (MLX kernel tests); an all-true row mask keeps it on the composed dense route
        allow = np.ones((T, off + T), np.bool_)
        got = F.mla_graph(o, q, lat, np.arange(off, off + T), allow, n_head=H, kv_lora=R, rope_dim=0, window=window, rope_base=1e4, masked=True,
                          k_b=k_b, v_b=v_b, state=state)
        q_all.append(q)
        want = _ref(q.reshape(T, H, NOPE), np.concatenate(lat_all), k_b, v_b, window)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        off += T


def test_long_prompt_is_tiled():
    rng, o = np.random.default_rng(1), NpOps()
    k_b, v_b = (rng.standard_normal((H, R, NOPE)).astype(np.float32), rng.standard_normal((H, VD, R)).astype(np.float32))
    state = type("Kv", (ST.MlaKV,), {"ops": o})()
    q, lat = _rows(rng, 1100)
    got = F.mla_graph(o, q, lat, np.arange(1100), np.ones((1100, 1100), np.bool_), n_head=H, kv_lora=R, rope_dim=0, window=0, rope_base=1e4,
                      masked=True, k_b=k_b, v_b=v_b, state=state)
    assert o.calls.count("tile") == 18                                        # ceil(1100 / 64)
    np.testing.assert_allclose(got, _ref(q.reshape(1100, H, NOPE), lat, k_b, v_b, 0), rtol=1e-4, atol=1e-5)


def test_route_order_is_heads_kernel_then_latent_kernel_then_dense():
    class Ops(NpOps):
        heads = latent = True

        def prompt_kernel(self, kind, s, sel, sinks, window):
            self.calls.append(("heads", kind))
            return np.zeros((s.T, H * VD), np.float32) if self.heads else None

        def latent_rows(self, kind, s, sel, sinks, window, short):
            self.calls.append(("latent", kind, short))
            return np.zeros((1, H, s.T, R), np.float32) if self.latent else None

    def run(T, heads, latent, **kw):
        o = Ops()
        o.heads, o.latent = heads, latent
        q, lat = _rows(np.random.default_rng(2), T)
        out = F.mla_graph(o, q, lat, np.arange(T), **{"window": 0, **kw}, n_head=H, kv_lora=R, rope_dim=0, rope_base=1e4,
                          k_b=np.ones((H, R, NOPE), np.float32), v_b=np.ones((H, VD, R), np.float32), state=type("Kv", (ST.MlaKV,), {"ops": o})())
        assert out.shape == (T, H * VD)
        return o.calls, bool(np.any(out))

    assert run(12, True, True) == ([("heads", "full")], False)
    assert run(12, False, True, window=5) == ([("heads", "window"), ("latent", "window", False)], False)
    assert run(12, False, False, allow=np.ones((12, 12), np.bool_), masked=True) == ([("heads", "mask"), ("latent", "mask", False)], True)
    assert run(3, True, True) == ([("latent", "full", True)], False)          # a decode / verify step never takes the many-row kernel


def test_gather_prefill_without_a_kernel():
    o = NpOps()
    ids = np.zeros((1, 1, 32), np.int32)
    args = (o, np.zeros((1, H, 1, 512), np.float32), np.zeros((1, H, 1, 0), np.float32), np.zeros((4, 512), np.float32), ids, None, 1.0, np.zeros((H, VD, 512), np.float32))
    assert F.gather_prefill(*args, kernel_only=True) is None
    o.flash_ref = lambda qa, *a: np.ones_like(qa)
    assert F.gather_prefill(*args).shape == (1, H * VD)


def test_state_containers():
    o = NpOps()
    kv = type("Kv", (ST.MlaKV,), {"ops": o})({"a": 1})
    kv.append(np.ones((3, R), np.float32), np.ones((3, 2), np.float32))
    snap = copy.deepcopy(kv)
    kv.append(np.full((1100, R), 2.0, np.float32), np.ones((1100, 2), np.float32))
    assert (kv.n, snap.n, type(snap)) == (1103, 3, type(kv)) and kv.lat[:3].max() == 1.0
    assert ST.rewind_mla(kv, 3, 1) and kv.n == 4
    k = np.ones((300, 2, 4), np.float32)
    g = type(kv)()
    assert ST.gqa_write(g, k, k)[0].shape == (1, 2, 300, 4) and g.gk.shape[2] == 512 and g.n == 300
    fx = type("Fx", (ST.FixedMlaKV,), {"ops": o})(100)
    fx["kv"] = np.ones((10, 4), np.float32)
    assert fx.grow_cap(500) == 100 and fx["kv"].shape == (100, 4) and fx["kv"][10:].max() == 0.0
    assert ST.rewind_mla(fx, None, 0) and not ST.rewind_mla({}, 0, 0)
    assert [ST.cap_bucket(n) for n in (1, 1025, 1500, 2049)] == [1024, 1280, 1536, 2560]


def test_grow_write_reallocates_in_steps_and_leaves_the_old_buffer():
    o = NpOps()
    a = ST.grow_write(o, None, 0, np.ones((1, 3, 2), np.float32), 4, 1)
    b = ST.grow_write(o, a, 3, np.full((1, 1, 2), 2.0, np.float32), 4, 1)
    c = ST.grow_write(o, b, 4, np.full((1, 2, 2), 3.0, np.float32), 4, 1)
    assert a.shape == b.shape == (1, 4, 2) and c.shape == (1, 8, 2)
    assert a[0, 3, 0] == 0 and c[0, :6, 0].tolist() == [1, 1, 1, 2, 3, 3]


def test_kpool_state_append_truncate_and_copy():
    st = type("Kp", (ST.KpoolState,), {"ops": NpOps()})({"kpool": 2})
    rows = np.arange(10, dtype=np.float32).reshape(5, 2)
    st.append_vg(rows[:3], rows[:3])
    st.append_pk(rows[None, :1])
    st.n = 3
    twin = copy.deepcopy(st)
    st.append_vg(rows[3:], rows[3:])
    st.append_pk(rows[None, 1:2])
    st.n = 5
    np.testing.assert_array_equal(st.val, rows)
    assert twin.val.shape[0] == 3 and twin.pk.shape[1] == 1
    st.truncate(3)
    assert st.n == 3 and st.val.shape[0] == 3 and st.pk_j == 1 and st.pk.shape[1] == 1
    st.append_pk(rows[None, 2:3])
    np.testing.assert_array_equal(st.pk[0], rows[[0, 2]])
    st.truncate(0)
    assert st.n == 0 and st.val is None and st.pk is None


@pytest.mark.parametrize("n", [2, 4, 6])
def test_fit_cols_cuts_or_pads_the_key_columns(n):
    m = np.ones((3, 4), np.bool_)
    out = fit_cols(NpOps(), m, n)
    assert out.shape == (3, n) and out[:, :4].all() and not out[:, 4:].any()


class HeadsOps(NpOps):
    """the launches of heads_prefill as a kernel that reports its block's log-sum-exp (the sink is joined by the common body)"""
    short_rows, heads_block = 0, 0
    exp2, logaddexp2, broadcast = staticmethod(np.exp2), staticmethod(np.logaddexp2), staticmethod(np.broadcast_to)

    def heads_ok(self, s): return True
    def heads_dtype(self, s): return "float32"
    def heads_query(self, s, dt): return s.q_nope[0].swapaxes(0, 1)
    def heads_weight(self, w, dt): return w
    def heads_up(self, lat, w): return lat[None] @ w

    def heads_attend(self, q, k, kpe, v, n0, b0, sinks, scale):
        self.calls.append(b0)
        sc = np.einsum("thd,hnd->thn", q, k) * scale
        sc = np.where((b0 + np.arange(k.shape[1])[None] <= n0 + np.arange(q.shape[0])[:, None])[:, None], sc, -np.inf)
        lse = np.logaddexp2.reduce(sc * F.LOG2E, -1)
        p = np.exp2(sc * F.LOG2E - np.where(np.isfinite(lse), lse, 0.0)[..., None])
        return np.einsum("thn,hnd->thd", p, v), lse


@pytest.mark.parametrize("sink", [False, True])
def test_heads_prefill_blocks_join(sink):
    """key blocks (some past the first rows' last key) and the sink give the softmax over all keys"""
    rng, T, S = np.random.default_rng(3), 12, 40
    k_b, v_b = rng.standard_normal((H, R, NOPE)).astype(np.float32), rng.standard_normal((H, VD, R)).astype(np.float32)
    q, lat = _rows(rng, T)[0], _rows(rng, S)[1]
    sinks = rng.standard_normal(H).astype(np.float32) if sink else None
    want = _ref(q.reshape(T, H, NOPE), lat, k_b, v_b, 0)
    if sink:
        sc = np.einsum("thn,hrn,sr->ths", q.reshape(T, H, NOPE), k_b, lat) * NOPE ** -0.5
        z = np.where((np.arange(S)[None] <= S - T + np.arange(T)[:, None])[:, None], np.exp(sc), 0.0).sum(-1)
        want = (want.reshape(T, H, VD) * (z / (z + np.exp(sinks)[None]))[..., None]).reshape(T, -1)
    for block, starts in ((0, [0]), (16, [0, 16, 32]), (7, list(range(0, S, 7)))):
        o = HeadsOps()
        o.heads_block = block
        s = F.MlaStep(o, q.reshape(T, H, NOPE).swapaxes(0, 1)[None], np.zeros((1, H, T, 0), np.float32), k_b, v_b, NOPE ** -0.5)
        s.lat, s.kpe = lat, np.zeros((S, 0), np.float32)
        np.testing.assert_allclose(F.mla_rows(o, s, sinks=sinks), want, atol=1e-5, rtol=1e-5)
        assert o.calls == starts


class _Blocks:
    """a selection that carries its key lists"""
    def __init__(self, mask): self.mask, self.built = mask, 0
    def key_lists(self): return "the selection's own lists", None

    def to_dense_mask(self, n):
        self.built += 1
        return self.mask[:, :n]


class _OnesKernel(F.ListKernel):
    """a list launch that covers everything: it reads the lists, its W_UV included"""
    def absorb_q(self, s): return np.zeros((H, s.T, R), np.float32)
    def absorb_v(self, s, o_lat): return np.ones((s.T, H * VD), np.float32)

    def attend(self, q, pool, ids, cnt, scale, R, sinks):
        self.o.calls.append(ids)
        return q


class SelectOps(NpOps):
    listed = False
    def contiguous(self, x): return x
    def arange_like(self, n, ref): return np.arange(n)
    def cumsum(self, x, axis): return np.cumsum(x, axis)

    def where(self, c, a, b):
        y = np.where(c, a, b)
        return y.astype(np.float32) if y.dtype.kind == "f" else y

    def put_along(self, x, idx, src, axis):
        x = x.copy()
        np.put_along_axis(x, idx, src, axis)
        return x
    def select_ok(self, kind, s, sinks, window): return kind == "mask"
    def rows_dtype(self, s): return "float32"
    def f16_absorb(self, k_b, v_b): return True
    def absorb16(self, x, w): return self.absorb(x, w)

    def list_kernel(self, s, sinks):
        s.ck = s.lat
        return _OnesKernel(self, "float32") if self.listed else None

    def select_attend(self, s, q, sel, sinks):
        sc = np.where(F.ListKernel(self).visible(sel, s.S - s.T, s.T, s.lat), np.einsum("htr,sr->hts", q[0], s.lat) * s.scale, -np.inf)
        return np.einsum("hts,sr->htr", self.softmax(sc), s.lat)[None]


@pytest.mark.parametrize("form", ["rows", "row1", "vec", "short", "wide", "blocks"])
def test_select_prefill_takes_every_mask_form(form, monkeypatch):
    monkeypatch.setattr(F.MlaStep, "reads_blocks", True)                          # a store whose kernels read the block selection
    rng, T = np.random.default_rng(4), 12
    k_b, v_b = rng.standard_normal((H, R, NOPE)).astype(np.float32), rng.standard_normal((H, VD, R)).astype(np.float32)
    q, lat = _rows(rng, T)
    m = rng.random((T, T)) < 0.5
    m[:, 0] = True
    if form in ("row1", "vec"):
        m = np.broadcast_to(m[:1], (T, T))
    if form == "short":
        m[:, 7:] = False
    sel = {"row1": m[:1], "vec": m[0], "short": m[:, :7], "wide": np.concatenate([m, np.ones((T, 3), bool)], 1), "blocks": _Blocks(m)}.get(form, m)

    def run(o, a):
        return F.mla_graph(o, q, lat, np.arange(T), a, n_head=H, kv_lora=R, rope_dim=0, window=0, rope_base=1e4, masked=True, k_b=k_b, v_b=v_b,
                           state=type("Kv", (ST.MlaKV,), {"ops": o})())
    o = SelectOps()
    np.testing.assert_allclose(run(o, sel), run(NpOps(), m), rtol=1e-4, atol=1e-5)          # against the masked dense route
    o = SelectOps()
    o.listed = True
    assert (run(o, sel) == 1).all() and getattr(sel, "built", 0) == (form == "blocks")      # a list launch never builds the mask
    want = [[j for j in range(t + 1) if m[t, j]] for t in range(T)]
    ids, = o.calls
    assert ids == "the selection's own lists" if form == "blocks" else [[j for j in r if j >= 0] for r in ids.tolist()] == want
