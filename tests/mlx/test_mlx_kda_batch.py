"""kda_batch: a batched round of kda layers is one kernel launch over all sessions, with the rows and the states of one kda() call per session: sessions of
unequal history, one leaving and one joining, 1 .. 12 rows each; and the compiled round (states packed by the round engine) == the eager one."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import FixedRecState  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402
from tests.mlx.test_mlx_kda_dec_fused import H, PARAMS, _q8, _weights  # noqa: E402

V = 32


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    dev0 = mx.default_device()
    mx.set_default_device(mx.gpu)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS.flush_pool()
    yield
    BD.ROUNDS.flush_pool()
    BD.ROUNDS._PROGS.clear()
    BD.ROUNDS._NO_COMPILE.clear()
    mx.set_default_device(dev0)


def _w(dtype=mx.float16):
    w, _ = _weights(0)
    return {n: mx.array(v).astype(mx.float32 if n in ("A_log", "dt_bias") else dtype) for n, v in w.items()}


def _lanes(prompts, w, be=None):
    N = lambda i, b, ins, outs, p=None, ws=None, st="": Node(i, b, tuple(ins), tuple(outs), p or {}, ws or {}, st, {})      # noqa: E731
    nodes = [N("embed", "embed", ["tokens"], ["e"], {"norm_eps": 0.0}, {"table": "emb"}),
             N("k", "kda", ["e"], ["a"], dict(PARAMS), {n: n for n in w if n not in ("emb", "head")}, "rec0"), N("r", "add", ["e", "a"], ["h"]),
             N("head", "lm_head", ["h"], ["logits"], {"vocab": V, "softcap": 0.0}, {"weight": "head"})]
    g = Graph("toy", {"vocab_size": V}, ("tokens", "pos"), ("logits",), nodes, {"rec0": {"kind": "recurrent"}})
    be, out, get = be or MLXBackend(), [], lambda n: w[n]                              # one weight getter: lanes of one program share it
    for ids in prompts:
        st = Stepper(Executor(g, be, get, lambda s, spec: FixedRecState()), chunk=64, compile=True)
        st.prefill(list(ids))
        out.append(st)
    return out


def _rounds(L, steps):
    toks, out = [3 + i for i in range(len(L))], []
    for _ in range(steps):
        am, lg = BD.batch_step(L, toks)
        mx.eval(am, lg)
        out.append(np.array(lg.astype(mx.float32)))
        toks = [int(v) for v in am.tolist()]
    return out


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])                       # float32: no fused kernel takes the rows
def test_compiled_round_equals_eager(monkeypatch, dtype):
    r = np.random.default_rng(3)
    w = {**_w(dtype), "emb": mx.array(r.standard_normal((V, H)).astype(np.float32)).astype(dtype), "head": mx.array(r.standard_normal((V, H)).astype(np.float32)).astype(dtype)}
    prompts = [[int(t) for t in r.integers(0, V, n)] for n in (5, 11, 2)]
    got = {}
    for on in (True, False):
        monkeypatch.setattr(BD.ROUNDS, "COMPILE", on)
        got[on] = _rounds(_lanes(prompts, w), 6)
        assert bool(BD.ROUNDS._PROGS) == on
        BD.ROUNDS.flush_pool()
        BD.ROUNDS._PROGS.clear()
    for a, b in zip(got[True], got[False]):
        assert (a.argmax(-1) == b.argmax(-1)).all()
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2 * np.abs(b).max())


def test_the_packed_states_follow_a_program_from_set_to_set(monkeypatch):
    """a lane leaves, another one joins, the first set comes back: one program per number of lanes, every lane goes on from its own recurrent state"""
    r = np.random.default_rng(5)
    w = {**_w(), "emb": mx.array(r.standard_normal((V, H)).astype(np.float32)).astype(mx.float16), "head": mx.array(r.standard_normal((V, H)).astype(np.float32)).astype(mx.float16)}
    prompts = [[int(t) for t in r.integers(0, V, n)] for n in (5, 11, 2, 7)]
    got = {}
    for on in (True, False):
        monkeypatch.setattr(BD.ROUNDS, "COMPILE", on)
        BD.ROUNDS._PROGS.clear()
        t0, L = BD.STAT["traces"], _lanes(prompts, w)
        got[on] = sum((_rounds(S, 3) for S in (L[:3], L[1:3], L[1:], [L[0], *L[2:]], [L[3]], L[:2], L[:3])), [])
        assert BD.STAT["traces"] - t0 == (3 if on else 0)
        BD.ROUNDS.flush_pool()
    for a, b in zip(got[True], got[False]):
        np.testing.assert_allclose(a, b, rtol=2e-2, atol=2e-2 * np.abs(b).max())


def _bits(a):
    return np.array(a.astype(mx.float32))


def _launches(*ys):
    """kda kernel launches of a lazy graph"""
    import io
    f = io.StringIO()
    mx.export_to_dot(f, *ys)
    return f.getvalue().count("CustomKernel")


@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("rows", [1, 3, 12])
def test_kda_batch_is_one_kda_per_session(rows, q8):
    be, r, w = MLXBackend(), np.random.default_rng(5), _w()
    if q8:
        from kyojin_core.ext.mlx import foreign_linear as FL
        w.update({n: FL.make_linear(_q8(np.array(w[n].astype(mx.float32)))[0], out_dtype=mx.float16) for n in ("f_b", "g_b")})
    core = {k: w.pop(k) for k in ("qkv", "f_a", "b", "g_a", "o")}
    core = {k: mx.round(v * 64) / 64 for k, v in core.items()}                    # coarse weights and rows: the products around the kernel are exact sums
    kw, rows_of = {**w, **core, **PARAMS}, lambda n: mx.array(r.integers(-2, 3, (n, H)).astype(np.float32)).astype(mx.float16)      # noqa: E731
    ref, got = [], []

    def join(n):
        a, b = FixedRecState(), FixedRecState()
        if n:
            x = rows_of(n)
            mx.eval(be.kda(x, state=a, **kw), be.kda(x, state=b, **kw))
        ref.append(a)
        got.append(b)
    for n in (5, 1, 0, 9, 3, 2, 7, 4, 6, 1):                                      # ten sessions: more than one launch over separate states holds
        join(n)
    for turn in range(4):
        if turn == 1:
            ref.pop(3), got.pop(3)                                                # one leaves
        if turn == 2:
            join(6)                                                               # one joins
        N = len(got)
        x = rows_of(N * rows)
        want = mx.concatenate([be.kda(x[i * rows:(i + 1) * rows], state=ref[i], **kw) for i in range(N)], 0)
        y = be.kda_batch(x, states=got, rows=rows, **kw)
        assert y is not None
        mx.eval(want, y)
        for a, b in zip(ref, got):
            np.testing.assert_array_equal(_bits(a["hist"]), _bits(b["hist"]))
            np.testing.assert_array_equal(_bits(a["S"]), _bits(b["S"]))
        np.testing.assert_allclose(_bits(y), _bits(want), atol=4e-3 * np.abs(_bits(want)).max())


def test_launches_do_not_grow_with_the_sessions():
    be, kw = MLXBackend(), {**_w(), **PARAMS}
    count = {}
    for n in (2, 8):
        sts = [FixedRecState() for _ in range(n)]
        for st in sts:
            mx.eval(be.kda(mx.ones((3, H), dtype=mx.float16), state=st, **kw))
        count[n] = _launches(be.kda_batch(mx.ones((n, H), dtype=mx.float16), states=sts, rows=1, **kw))
    assert count[2] == count[8] == 1, count
