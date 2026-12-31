"""attn_gqa_bias_sink_batch on Metal: one row for each of N sessions in the launches of one, with the bits of one call per session: a global store, rings
before and after they wrap, one and several key splits, more sessions than one launch binds, a session leaving, a traced step."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.graph.mla_state import FixedBiasSinkKV  # noqa: E402

NH, NKV, HD, EXT = 8, 2, 128, 64


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _rows(r, n, dt):
    g = lambda *s, t=dt: mx.array(r.standard_normal(s).astype(np.float32)).astype(t)
    return g(n, NH * HD), g(n, NKV * HD), g(n, NKV * HD), g(n, NH, EXT, t=mx.float32), g(n, NH, t=mx.float32)


def _stores(be, r, lens, cap, dt, kw):
    out = [[FixedBiasSinkKV(cap, dict(kw)) for _ in lens] for _ in range(2)]
    for i, n in enumerate(lens):
        x = _rows(r, n, dt)
        for states in out:
            be.attn_gqa_bias_sink(*x, mx.arange(n, dtype=mx.int32), state=states[i], **kw)
    return out


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("glob,window,cap,lens", [(True, 0, 1024, (5, 300, 700, 40)), (True, 0, 96, (5, 30, 70)), (False, 512, 2048, (5, 300, 511, 900)),
                                                  (False, 64, 2048, (9, 63, 200)), (True, 0, 256, (9,) * 11)])
def test_n_sessions_have_the_bits_of_each(glob, window, cap, lens, dt):
    be, r = MLXBackend(), np.random.default_rng(0)
    kw = dict(n_head=NH, n_kv=NKV, head_dim=HD, ext=EXT, glob=glob, window=window)
    one, many = _stores(be, r, lens, cap, dt, kw)
    at = list(lens)
    step = lambda *a: be.attn_gqa_bias_sink_batch(*a, states=many, rows=1, **kw)
    for i in range(6):
        if i == 4:                                                    # a session leaves
            one, many, at = one[1:], many[1:], at[1:]
        x, pos = _rows(r, len(at), dt), mx.array(at, dtype=mx.int32)
        ref = mx.concatenate([be.attn_gqa_bias_sink(*(t[j:j + 1] for t in x), pos[j:j + 1], state=s, **kw) for j, s in enumerate(one)])
        y = mx.compile(step, inputs=many, outputs=many)(*x, pos) if i == 3 else step(*x, pos)
        assert y is not None and y.dtype == ref.dtype and mx.array_equal(y, ref)
        at = [p + 1 for p in at]
        for a, b in zip(one, many):
            assert all(mx.array_equal(a[n], b[n]) for n in ("k", "v", "kpos", "last_p0"))


def test_the_loop_keeps_what_it_does_not_take():
    be, r = MLXBackend(), np.random.default_rng(1)
    kw = dict(n_head=NH, n_kv=NKV, head_dim=HD, ext=EXT, glob=True, window=0)
    x, pos = _rows(r, 2, mx.float16), mx.array([20, 30], dtype=mx.int32)
    ask = lambda states, rows=1: be.attn_gqa_bias_sink_batch(*x, pos, states=states, rows=rows, **kw)
    _, many = _stores(be, r, (20, 30), 256, mx.float16, kw)
    assert ask(many[:1], 2) is None                                                                     # several rows of one session
    assert ask([many[0], FixedBiasSinkKV(256, dict(kw))]) is None                                       # a store to allocate
    many[0].live = 64
    assert ask(many) is None and "last_p0" in many[0] and int(many[0]["last_p0"][0]) == 0               # two lengths: nothing written


def test_a_step_that_owns_the_global_stores_writes_them_in_place_with_the_same_bits():
    from types import SimpleNamespace

    from kyojin_core.backends import mlx_batch_decode as BD
    from kyojin_core.kv import own_rows
    be, r, lens = MLXBackend(), np.random.default_rng(2), (20, 90, 200)
    kw = dict(n_head=NH, n_kv=NKV, head_dim=HD, ext=EXT, glob=True, window=0)
    one, many = _stores(be, r, lens, 256, mx.bfloat16, kw)
    lanes, own, at = [SimpleNamespace(ex=SimpleNamespace(state={"0": s})) for s in many], own_rows.Owner(), list(lens)
    snap = dict(many[0])
    held = {n: np.array(snap[n][:lens[0]].astype(mx.float32)) for n in ("k", "v", "kpos")}

    def step(*a):
        with own_rows.writing():
            return be.attn_gqa_bias_sink_batch(*a, states=many, rows=1, **kw)
    fn = None
    for i in range(5):
        if i == 3:                                                    # a rewind of every session
            at = [p - 2 for p in at]
        x, pos = _rows(r, len(at), mx.bfloat16), mx.array(at, dtype=mx.int32)
        ref = mx.concatenate([be.attn_gqa_bias_sink(*(t[j:j + 1] for t in x), pos[j:j + 1], state=s, **kw) for j, s in enumerate(one)])
        own.take(BD.XP, lanes, at)
        fn = fn or mx.compile(step, inputs=many, outputs=many)
        y = fn(*x, pos)
        mx.eval(y, many)
        own.wrote(lanes, at)
        assert mx.array_equal(y, ref)
        for a, b in zip(one, many):
            assert all(mx.array_equal(a[n], b[n]) for n in ("k", "v", "kpos"))
        at = [p + 1 for p in at]
    assert all((np.array(snap[n][:lens[0]].astype(mx.float32)) == h).all() for n, h in held.items())
    assert FixedBiasSinkKV(64, {"glob": False, "window": 32}).appends == {}                             # a ring stays functional
