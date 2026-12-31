"""attn_mla_batch: a decode / verify step of N sessions of absorbed MLA is one attention launch over all their key buffers, with the bits of one attn_mla()
call per session: unequal lengths, one session leaving and one joining, 1 and 3 rows, both step kernels, sinks, window, key lists and masks, stores written at pos and growing ones."""
import copy
import io

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends import mlx_mla as M  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import mla_dec_nax as NX  # noqa: E402
from kyojin_core.graph.batch import split_node  # noqa: E402
from kyojin_core.graph.qsa_allow import key_mask  # noqa: E402

H, R, VD = 8, 512, 32


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _g(r, *s, sc=1.0, dt=mx.float16):
    return mx.array((r.standard_normal(s) * sc).astype(np.float32)).astype(dt)


def _exact(r, *s, dt=mx.float16):
    """small integers: the absorb products are exact at any row count, so the rows of the two forms compare bit by bit"""
    return mx.array(r.integers(-2, 3, s).astype(np.float32)).astype(dt)


def _state(be, r, n, kw, rd, cap, dt, grow=False):
    spec = {"kind": "kv", "kv_lora": R}
    st = M.MlaKV(spec) if grow else M.new_state_fixed(cap)("kv0", spec)
    for a in range(0, n, 512):
        T = min(512, n - a)
        be.attn_mla(_exact(r, T, H * kw["hd"], dt=dt), _g(r, T, R + rd, dt=dt), mx.arange(a, a + T, dtype=mx.int32), state=st, **{k: v for k, v in kw.items() if k != "hd"})
        mx.eval(_keys(st))
    return st


def _keys(st):
    return (st.lat, st.kpe) if isinstance(st, M.MlaKV) else st["kv"]


class Lists:
    """an indexer selection that carries its key lists (graph/sparse_mla form)"""

    def __init__(self, ids, n): self.ids, self.n = ids, n
    def key_lists(self): return self.ids, None
    def to_dense_mask(self, n=None): return key_mask(M.get_ops("mlx"), self.ids, self.ids >= 0, n or self.n)


def _allow(kind, r, n, T):
    if kind == "ids":
        idx = np.stack([np.sort(r.choice(n, 64, replace=False)) for _ in range(T)]).astype(np.int32)
        return Lists(mx.array(idx), n + T)
    if kind == "mask":
        return mx.array((r.random((T, n + T)) > 0.3) | (np.arange(n + T) == 0))
    return None


CASES = [dict(rd=64), dict(rd=64, sinks=True), dict(rd=64, window=300), dict(rd=0), dict(rd=0, dt=mx.float32), dict(rd=64, sel="ids"), dict(rd=0, sel="ids"),
         dict(rd=64, sel="mask", sinks=True), dict(rd=64, cap=600)]


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(f"{k}{getattr(v, 'size', v)}" for k, v in c.items()))
@pytest.mark.parametrize("grow", [False, True], ids=["fixed", "growing"])
def test_one_launch_has_the_bits_of_one_call_per_session(case, rows, grow):
    r, be = np.random.default_rng(11), MLXBackend()
    rd, dt, sel, cap = case["rd"], case.get("dt", mx.float16), case.get("sel"), case.get("cap", 2048)
    nope = 64
    kw = dict(n_head=H, kv_lora=R, rope_dim=rd, window=case.get("window", 0), k_b=_exact(r, H, R, nope, dt=dt) / 32, v_b=_g(r, H, VD, R, sc=.05, dt=dt),
              sinks=_g(r, H) if case.get("sinks") else None, masked=sel is not None)
    fill = dict(kw, hd=nope + rd, masked=False, window=0)
    lens = [410, 70, 530, 128] if cap == 600 else [1500, 70, 700, 1201]
    keep = [(n, _state(be, r, n, fill, rd, cap, dt, grow)) for n in lens]
    ref = [(n, _copy(st)) for n, st in keep]
    for turn in range(3):
        if turn == 1:
            keep.pop(1), ref.pop(1)                                                    # one leaves
        if turn == 2:
            st = _state(be, r, 90, fill, rd, cap, dt, grow)                              # one joins
            keep.append((90, st)), ref.append((90, _copy(st)))
        N = len(keep)
        q, kva = _exact(r, N * rows, H * (nope + rd), dt=dt), _g(r, N * rows, R + rd, dt=dt)
        pos = mx.array(np.concatenate([np.arange(n, n + rows) for n, _ in keep]).astype(np.int32))
        allow = [_allow(sel, r, n, rows) for n, _ in keep] if sel else None
        want = mx.concatenate(split_node(be, "attn_mla", (q, kva, pos, allow), kw, [(i * rows, (i + 1) * rows) for i in range(N)], N * rows, pos, [s for _, s in ref]), 0)
        got = be.attn_mla_batch(q, kva, pos, allow, states=[s for _, s in keep], rows=rows, **kw)
        if grow and not rd:                                                             # no step kernel for growing NoPE keys: row by row, as alone
            assert _kernels(got) == 0
        else:
            assert _kernels(got) in (1, 2), "one attention launch, or one and its merge, for all sessions"
        mx.eval(want, got)
        for (_, a), (_, b) in zip(ref, keep):
            for x, y in zip(_parts(a), _parts(b)):
                np.testing.assert_array_equal(np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32)))
        w, g = np.array(want.astype(mx.float32)), np.array(got.astype(mx.float32))
        assert np.abs(w).max() > 0
        np.testing.assert_allclose(g, w, atol=2e-3 * np.abs(w).max())                      # W_UV sums more rows at once: rounding only
        keep, ref = [(n + rows, s) for n, s in keep], [(n + rows, s) for n, s in ref]


def _parts(st):
    k = _keys(st)
    return k if isinstance(k, tuple) else (k,)


def _copy(st):
    if isinstance(st, M.MlaKV):
        return copy.deepcopy(st)
    new = M.new_state_fixed(st.maxcap)("kv0", dict(st.spec))
    new["kv"] = mx.array(np.array(st["kv"]))
    return new


def _kernels(y):
    f = io.StringIO()
    mx.export_to_dot(f, y)
    return f.getvalue().count("CustomKernel")


@pytest.mark.parametrize("rd", [64, 0])
def test_latent_rows_are_bit_equal(rd):
    """the latent outputs of the step kernels == one launch per session, bit by bit"""
    from kyojin_core.ext.mlx import mla_decode_vec as MV
    r, N, C, T = np.random.default_rng(2), 5, 1536, 2
    qa, qp = _g(r, 1, H, N * T, R, sc=.2), _g(r, 1, H, N * T, rd, sc=.2)
    bufs = [_g(r, 1, 1, C, R + rd) for _ in range(N)]
    at = [3, 1400, 700, 1, 1029]
    pos = mx.array(np.concatenate([[a, a + 1] for a in at]).astype(np.int32))
    forms = [(MV.attend_sessions, MV.attend, (0, None))] + ([(NX.attend_sessions, NX.attend, ())] if rd and NX.nax_ok() else [])
    for many, one, mid in forms:
        got = many(qa, qp, bufs, pos, *mid, None, 0.05, 0)
        for i in range(N):
            s = slice(i * T, (i + 1) * T)
            want = one(mx.contiguous(qa[:, :, s]), mx.contiguous(qp[:, :, s]), bufs[i], pos[i * T:i * T + 1], *mid, None, 0.05, 0)
            np.testing.assert_array_equal(np.array(got[:, :, s]), np.array(want))
