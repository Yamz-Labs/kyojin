"""GLM-5.3 prefill experts (NVFP4, clamped SwiGLU `limit`): by default ForeignSwitchGLU takes the grouped kqgmm GEMM on the stored rows (V1's served GLM default,
always on), not the fp16 expert-stack decode. Checked against the same math on the stored NVFP4 bytes (float64
dequant, fp16 roundings of the stored path). Metal only; small shapes (12 experts, 1024 x 1024)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_kqgmm as KQ, foreign_linear as FL  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

E, N, KD, LIMIT = 12, 1024, 1024, 7.0
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float64)


def _dev(n, k, seed, gscale):
    r = np.random.default_rng(seed)
    d = object.__new__(FL.DevPack)
    d.fmt, d.n, d.k, d.E, d.rowgs, d._views, d.w, d.w16, d.mq, d.tl = "nvfp4", n, k, E, False, {}, None, None, None, None
    d.qs = mx.array(r.integers(0, 2 ** 32, (E, n, k // 8), dtype=np.uint32))
    sc = r.integers(0, 0x70, (E, n, k // 32, 2), dtype=np.uint16)
    d.meta = mx.array((sc[..., 0] | (sc[..., 1] << 8)).astype(np.uint16))
    d.gs = mx.array((r.uniform(0.5, 1.5, E) * gscale).astype(np.float32))
    return d


def _ref_w(d, e):
    qs, meta = np.array(d.qs[e]).astype(np.uint32), np.array(d.meta[e]).astype(np.uint32)
    n = qs.shape[0]
    v = LUT[((qs[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(n, -1)]

    def e4m3(b):
        b = (b & 127).astype(np.int64)
        ex, m = b >> 3, b & 7
        return np.where(ex == 0, m * 2.0 ** -9, (1 + m / 8.0) * 2.0 ** (ex - 7.0))
    s = np.repeat(np.stack([e4m3(meta & 255), e4m3(meta >> 8)], -1).reshape(n, -1), 16, axis=1)
    return v * s * float(np.array(d.gs[e]))


def _ref_mlp(g, u, d, x, ids, K):
    xs, idn = np.array(x).astype(np.float64), np.array(ids)
    out, cache = [], {}
    for s in range(len(idn)):
        e = int(idn[s])
        if e not in cache:
            cache[e] = tuple(_ref_w(p, e) for p in (g, u, d))
        wg, wu, wd = cache[e]
        a = np.minimum((wg @ xs[s // K]).astype(np.float16).astype(np.float64), LIMIT)
        b = np.clip((wu @ xs[s // K]).astype(np.float16).astype(np.float64), -LIMIT, LIMIT)
        h = (a / (1.0 + np.exp(-a)) * b).astype(np.float16).astype(np.float64)
        out.append(wd @ h)
    return np.stack(out)


def _run(monkeypatch):
    r = np.random.default_rng(7)
    g, u, d = _dev(N, KD, 1, 2e-3), _dev(N, KD, 2, 2e-3), _dev(KD, N, 3, 3e-4)
    T, K = 40, 4                                                                  # 160 slots > GATHER_MAX: the prefill branch
    x = mx.array(r.normal(0, 1.0, (T, KD)).astype(np.float16))
    ids = mx.array(r.integers(0, E, T * K).astype(np.uint32))
    calls = []
    real = KQ.KqGrouped.down
    monkeypatch.setattr(KQ.KqGrouped, "down", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    with mx.stream(mx.gpu):                                                       # tests/mlx defaults to the CPU; the served prefill runs on the GPU
        y = FL.ForeignSwitchGLU(g, u, d, limit=LIMIT)(x.reshape(1, T, KD), ids.reshape(1, T, K))
        mx.eval(y)
    ref = _ref_mlp(g, u, d, x, ids, K)
    got = np.array(y).astype(np.float64).reshape(ref.shape)
    err, top = np.abs(got - ref).max(), np.abs(ref).max()
    assert np.isfinite(got).all() and top > 0 and err <= 3e-3 * top + 1e-6, (err, top)
    return calls


def test_glm_prefill_experts_take_kqgmm_by_default(monkeypatch):
    assert _run(monkeypatch), "the clamped-SwiGLU prefill did not reach the kqgmm GEMM"


def _run_nax(monkeypatch, T=160):
    from kyojin_core.ext.mlx import foreign_kqnax as NX
    r = np.random.default_rng(11)
    g, u, d = _dev(N, KD, 1, 2e-3), _dev(N, KD, 2, 2e-3), _dev(KD, N, 3, 3e-4)
    K = 4                                                                         # 640 slots >= 48 rows x 12 experts: the tile-decode schedule's range
    x = mx.array(r.normal(0, 1.0, (T, KD)).astype(np.float16))
    ids = mx.array(r.integers(0, E, T * K).astype(np.uint32))
    calls = []
    real = NX.NaxGrouped.down
    monkeypatch.setattr(NX.NaxGrouped, "down", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    with mx.stream(mx.gpu):
        y = FL.ForeignSwitchGLU(g, u, d, limit=LIMIT)(x.reshape(1, T, KD), ids.reshape(1, T, K))
        mx.eval(y)
    ref = _ref_mlp(g, u, d, x, ids, K)
    got = np.array(y).astype(np.float64).reshape(ref.shape)
    err, top = np.abs(got - ref).max(), np.abs(ref).max()
    assert np.isfinite(got).all() and top > 0 and err <= 3e-3 * top + 1e-6, (err, top)
    return calls


def test_glm_prefill_experts_take_the_tile_decode_schedule_by_default(monkeypatch):
    assert _run_nax(monkeypatch), "640 NVFP4 slots did not reach foreign_kqnax"

