"""Launches removed from the chain of a decode step give the bits of the launches they replace."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import moe as M  # noqa: E402
from tests.core.test_mlx_moe_chain_concurrent import _stack  # noqa: E402


@pytest.fixture(autouse=True)
def gpu():
    d = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(d)


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("taps", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("D,k", [(2048, 3), (1000, 4), (96, 2)])
def test_gated_conv_in_one_launch(dt, taps, D, k, monkeypatch):
    mx.random.seed(D + k)
    kw = dict(k=k, in_proj=(mx.random.normal((3 * D, D)) / D ** 0.5).astype(dt), out_proj=mx.eye(D).astype(dt), conv=mx.random.normal((D, 1, k)).astype(taps))
    rows = [(mx.random.normal((n, D)) * 3).astype(dt) for n in (5, 1, 1, 3, 1)]

    def run(be):
        st, out = {}, []
        for x in rows:
            out += [be.gated_short_conv(x, state=st, **kw), st["conv"]]
        return out
    one, ref = MLXBackend(), MLXBackend()
    ref.gated_conv_mix = None
    calls, real = [], one.gated_conv_mix
    one.gated_conv_mix = lambda *a: calls.append(1) or real(*a)
    for a, b in zip(run(one), run(ref)):
        assert a.dtype == b.dtype and a.shape == b.shape and mx.array_equal(a, b)
    assert len(calls) == len(rows)


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 3])
def test_experts_store_the_stream_type_and_take_unsigned_ids(dt, rows):
    E, k, H, F = 16, 4, 1024, 1024
    m = M.MoeGather(_stack(H, F, [3] * E, 1), _stack(H, F, [3] * E, 2), _stack(F, H, [3] * E, 3), k)
    r = np.random.default_rng(rows)
    x = mx.array((r.standard_normal((rows, H)) * 0.5).astype(np.float16))
    ids = np.stack([r.choice(E, k, replace=False) for _ in range(rows)])
    w = mx.array(r.uniform(0, 1, (rows, k)).astype(np.float32))
    ref = m(x, mx.array(ids.astype(np.int32)), w)
    y = m(x, mx.array(ids.astype(np.uint32)), w, out_dtype=dt)
    assert ref.dtype == mx.float32 and mx.array_equal(y.astype(dt), ref.astype(dt)) and (y.dtype == dt or rows > 1)       # the grouped path of 2+ rows may stay fp32


def test_gated_conv_takes_any_row_count_with_one_pipeline(monkeypatch):
    """the rows per session are an input, not a template: a new prompt length builds nothing, and a prefix keeps the bits of the whole"""
    from kyojin_core.ext.mlx import gpu_port_glue as G
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    seen, run = [], G._run
    monkeypatch.setattr(G, "_run", lambda op, ins, grid, tg, outs, tmpl=(), **k: (seen.append((op, str(tmpl))), run(op, ins, grid, tg, outs, tmpl, **k))[1])
    D, k = 256, 3
    mx.random.seed(5)
    x, hist, taps = mx.random.normal((130, 3 * D)).astype(mx.float16), mx.random.normal((k - 1, D)), mx.random.normal((D, k))
    whole, seq = G.gated_conv(x, [hist], taps)
    for T in (1, 17, 41):
        y, s = G.gated_conv(x[:T], [hist], taps)
        assert mx.array_equal(y, whole[:T]).item() and mx.array_equal(s[0], seq[0, :k - 1 + T]).item()
    assert len(set(seen)) == 1 and len(seen) == 4
