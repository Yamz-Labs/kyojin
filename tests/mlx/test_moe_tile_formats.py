# SPDX-License-Identifier: MIT
"""ext/mlx/foreign_kqnax.PackedGrouped: product + activation in one launch on PackedExperts stacks, every 4-bit block format x activation x row layout x tile
against an fp64 forward of the dequantized weights."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_kqnax as NX, metal_nax as MN  # noqa: E402
from kyojin_core.graph import packed_experts as PX  # noqa: E402
from kyojin_core.graph.grouped_experts import run  # noqa: E402

E, H, F, T, K = 6, 128, 256, 97, 3
pytestmark = pytest.mark.skipif(not MN.nax_available(), reason="needs the M5 tensor units")


def _stack(n, k, mode, rows, seed, group=64, sdt=mx.float16):
    w = mx.random.normal((E, n, k), key=mx.random.key(seed)).astype(mx.float16) * (k ** -0.5)
    fac = mx.random.uniform(0.5, 1.5, (E,), key=mx.random.key(seed + 50)) if mode == "nvfp4" else None
    if mode == "affine":
        q, s, b = mx.quantize(w.astype(sdt), group_size=group, bits=4)
        d, st = mx.dequantize(q, s, b, group_size=group, bits=4), PX.PackedExperts(q, s, mode, None, rows, biases=b, group_size=group, bits=4)
    else:
        q, s = mx.quantize(w, mode=mode)
        d, st = mx.dequantize(q, s, mode=mode), PX.PackedExperts(q, s, mode, fac, rows)
    d = np.array(d.astype(mx.float32)).astype(np.float64)
    return st, d if fac is None else d * np.array(fac).astype(np.float64)[:, None, None]


def _act(y, act, rows, beta, lb, lim):
    if act == "relu2_clamp":
        return np.maximum(lim * np.tanh(y / lim), 0) ** 2
    g, u = (y[:, 0::2], y[:, 1::2]) if rows == "interleaved" else (y[:, :F], y[:, F:])
    if act == "situ":
        return beta * np.tanh(g / beta) / (1 + np.exp(-g)) * lb * np.tanh(u / lb)
    if lim:
        g, u = np.minimum(g, lim), np.clip(u, -lim, lim)
    return g / (1 + np.exp(-g)) * u


def _check(mode, act, rows, dtype, lim, plan, group=64):
    with mx.stream(mx.gpu):
        gu, wg = _stack(F if act == "relu2_clamp" else 2 * F, H, mode, rows, 1, group)
        dn, wd = _stack(H, F, mode, "concat", 2, group)
        r = np.random.default_rng(3)
        x = mx.array(r.normal(0, 1.0, (T, H)).astype(np.float32)).astype(dtype)
        sel = np.stack([r.permutation(E)[:K] for _ in range(T)]).astype(np.uint32)
        w = r.random((T, K)).astype(np.float32)
        c = PX.check(x, mx.array(sel), mx.array(w), act=act, gate_up=gu, down=dn, beta=8.0, linear_beta=6.0, clamp=lim)
        assert NX.PackedGrouped.reads(gu) and NX.PackedGrouped.reads(dn)
        got = np.array(run(NX.PackedGrouped(c, gu, dn, plan), c)).astype(np.float64)
    xs, ref = np.array(x.astype(mx.float32)).astype(np.float64), np.zeros((T, H))
    for j in range(K):
        y = np.einsum("tnk,tk->tn", wg[sel[:, j]], xs)
        ref += np.einsum("tnk,tk->tn", wd[sel[:, j]], _act(y, act, rows, 8.0, 6.0, lim)) * w[:, j, None]
    err, top = np.abs(got - ref).max(), np.abs(ref).max()
    tol = 8e-3 if dtype == mx.bfloat16 and mode != "affine" else 2e-3
    assert top > 0 and np.isfinite(got).all() and err <= tol * top, (err / top)


@pytest.mark.parametrize("mode", ["nvfp4", "mxfp4", "affine"])
@pytest.mark.parametrize("act,rows,lim", [("relu2_clamp", "concat", 2.0), ("swiglu", "concat", 0.0), ("swiglu", "interleaved", 0.75), ("situ", "interleaved", 0.0)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_format_by_activation(mode, act, rows, lim, dtype):
    _check(mode, act, rows, dtype, lim, NX.PLAN)


@pytest.mark.parametrize("group", [32, 128])
def test_affine_groups(group):
    _check("affine", "swiglu", "concat", mx.float16, 0.0, NX.PLAN, group)


@pytest.mark.parametrize("plan", [NX.THIN, NX.Tile(64), NX.Tile(128, 128, 0), NX.Tile(192, 64), NX.Tile(256)])
def test_tiles(plan):
    _check("mxfp4", "relu2_clamp", "concat", mx.bfloat16, 16.0, plan)


@pytest.mark.parametrize("mode,act,lim", [("mxfp4", "relu2_clamp", 16.0), ("affine", "swiglu", 0.0)])
def test_served_route_is_no_less_exact_than_the_pass(monkeypatch, mode, act, lim):
    """the engine takes the launch for a prompt chunk, and its distance to fp32 rows on fp32 products is not above that of the per-expert pass"""
    from kyojin_core.backends import mlx_moe_experts as ME
    with mx.stream(mx.gpu):
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
        gu, wg = _stack(F if act == "relu2_clamp" else 2 * F, H, mode, "concat", 1, sdt=mx.bfloat16)          # scales in the type of the stream: another 16-bit type sends MLX's product to fp32
        dn, wd = _stack(H, F, mode, "concat", 2, sdt=mx.bfloat16)
        r = np.random.default_rng(5)
        x = mx.array(r.normal(0, 1.0, (T, H)).astype(np.float32)).astype(mx.bfloat16)
        sel = np.stack([r.permutation(E)[:K] for _ in range(T)]).astype(np.uint32)
        w = r.random((T, K)).astype(np.float32)
        kw = dict(act=act, gate_up=gu, down=dn, clamp=lim)
        hits, real = [], NX.PackedGrouped.down
        monkeypatch.setattr(NX.PackedGrouped, "down", lambda *a: (hits.append(1), real(*a))[1])
        new = np.array(PX.run(ME.MlxPacked(), x, mx.array(sel), mx.array(w), **kw).astype(mx.float32)).astype(np.float64)
        assert hits
        monkeypatch.setattr(ME.MlxPacked, "grouped", lambda s, c: (None, ()))
        old = np.array(PX.run(ME.MlxPacked(), x, mx.array(sel), mx.array(w), **kw).astype(mx.float32)).astype(np.float64)
    xs, ref = np.array(x.astype(mx.float32)).astype(np.float64), np.zeros((T, H))
    for j in range(K):
        ref += np.einsum("tnk,tk->tn", wd[sel[:, j]], _act(np.einsum("tnk,tk->tn", wg[sel[:, j]], xs), act, "concat", 0, 0, lim)) * w[:, j, None]
    rms = lambda y: np.sqrt(((y - ref) ** 2).mean())
    assert rms(new) <= 1.05 * rms(old), (rms(new), rms(old))


@pytest.mark.parametrize("ty,dt,most", [("bfloat", mx.bfloat16, 0), ("half", mx.float16, 2)])
@pytest.mark.parametrize("lim", [1.0, 3.7, 10.0, 16.0, 30.0])
def test_the_short_clamp_has_the_bits_of_the_precise_tanh(ty, dt, most, lim):
    """every 16-bit input: relu(L tanh(a / L))^2 of the tile kernel == the text with metal::precise::tanh once rounded (fp16: `most` ties at 1 ulp)"""
    x = mx.array(np.arange(65536, dtype=np.uint16)).view(dt)
    src = f"const uint i = thread_position_in_grid.x; const float a = float(x[i]); s[i] = {ty}({NX._unary('relu2_clamp', lim)}); p[i] = {ty}({NX.unary_text('a', 'relu2_clamp', lim)});"
    s, p = mx.fast.metal_kernel(name=f"clamp_{ty}_{int(lim * 10)}", input_names=["x"], output_names=["s", "p"], header=NX._RELU2_CLAMP, source=src)(
        inputs=[x], grid=(65536, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(65536,)] * 2, output_dtypes=[dt] * 2)
    d = np.abs(np.array(s.view(mx.uint16)).astype(int) - np.array(p.view(mx.uint16)).astype(int))[np.array(mx.isfinite(x))]
    assert d.max() <= (1 if most else 0) and (d > 0).sum() <= most
