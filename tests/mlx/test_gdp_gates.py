"""gated DeltaProduct step: the gate projections a / b computed inside the launch == the two GEMVs in front of it (solo and batched sessions, state
carried over calls), and dense 16-bit weights of the stream dtype only. Metal only."""
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal only", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import gdn_fuse as GF  # noqa: E402

D, NK, NV, DK, DV, HH = 256, 4, 8, 128, 64, 3
GEO = dict(n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=4, n_hh=HH)


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _spy(monkeypatch):
    seen, real = [], GF.KN._kern

    def spy(*a, **k):
        seen.append(k.get("name", a[1] if len(a) > 1 else None))
        return real(*a, **k)

    monkeypatch.setattr(GF.KN, "_kern", spy)
    return seen


def _run(dt, T, N, calls=3):
    W = NK * DK * (1 + HH) + NV * HH * DV
    mx.random.seed(1)
    rnd = lambda *s, sc=.5, d=dt: (mx.random.normal(s) * sc).astype(d)
    w = dict(qkv=rnd(W, D, sc=D ** -.5), z=rnd(NV * DV, D, sc=D ** -.5), a=rnd(NV, D, sc=D ** -.5), b=rnd(NV * HH, D, sc=D ** -.5),
             o=rnd(D, NV * DV, sc=(NV * DV) ** -.5), conv=rnd(W, 4), A_log=rnd(NV, d=mx.float32), dt_bias=rnd(NV), norm=rnd(NV * DV, sc=.1) + 1)
    be, states, out = MLXBackend(), [{} for _ in range(N)], []
    kw = dict(n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=4, eps=1e-5, n_hh=HH, gate_first=True, **w)
    for _ in range(calls):
        x = rnd(N * T, D)
        y = be.gdn(x, state=states[0], **kw) if N == 1 else be.gdn_batch(x, states=states, rows=T, **kw)
        mx.eval(y, states)
        out.append(y.astype(mx.float32))
    return mx.concatenate(out), mx.stack([s["S"] for s in states])


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("T,N", [(1, 1), (8, 1), (1, 2), (1, 8), (3, 3)])
def test_gates_inside_match(monkeypatch, dt, T, N):
    seen = _spy(monkeypatch)
    y1, S1 = _run(dt, T, N)
    assert "gdp_rows_gates" in seen and "gdp_rows" not in seen
    monkeypatch.setattr(GF._Kernels, "takes_gates", staticmethod(lambda *a, **k: False))
    seen.clear()
    y0, S0 = _run(dt, T, N)
    assert "gdp_rows" in seen and "gdp_rows_gates" not in seen
    for got, ref in ((y1, y0), (S1, S0)):
        assert mx.abs(got - ref).max().item() <= 5e-3 * mx.abs(ref).max().item()


def test_gates_stay_outside():
    x, a, b = (mx.zeros((r, D), mx.bfloat16) for r in (1, NV, NV * HH))
    take = GF.GDP.takes_gates
    assert take(x, a, b, 1, **GEO)
    assert not take(x, a, b, 9, **GEO)                              # past the one-launch row count
    assert not take(x, a.astype(mx.float32), b, 1, **GEO)           # another dtype than the stream
    assert not take(x, (a,), b, 1, **GEO)                           # a stored format, not a plain array


def test_verify_rewind_keeps_gates():
    """a verify call of 4 rows cut back to 2 (the replay of the step kernel on the kept rows) == a call of those 2 rows"""
    W = NK * DK * (1 + HH) + NV * HH * DV
    mx.random.seed(2)
    rnd = lambda *s, sc=.5, d=mx.bfloat16: (mx.random.normal(s) * sc).astype(d)
    w = dict(qkv=rnd(W, D, sc=D ** -.5), z=rnd(NV * DV, D, sc=D ** -.5), a=rnd(NV, D, sc=D ** -.5), b=rnd(NV * HH, D, sc=D ** -.5),
             o=rnd(D, NV * DV, sc=(NV * DV) ** -.5), conv=rnd(W, 4), A_log=rnd(NV, d=mx.float32), dt_bias=rnd(NV), norm=rnd(NV * DV, sc=.1) + 1)
    kw = dict(n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=4, eps=1e-5, n_hh=HH, gate_first=True, **w)
    x, be, st, ref = rnd(4, D), MLXBackend(), {}, {}
    be.gdn(rnd(1, D), state=st, **kw)
    mx.eval(st)
    before = {k: st[k] for k in ("hist", "S")}
    ref.update(before)
    be._rec_cap = []
    be.gdn(x, state=st, **kw)
    (_, replay, arrays), = be._rec_cap
    be._rec_cap = None
    got = replay(arrays, 2, before)
    be.gdn(x[:2], state=ref, **kw)
    assert mx.array_equal(got["S"], ref["S"]) and mx.array_equal(got["hist"], ref["hist"])
