"""q3_k / q2_k prefill experts (Hy4 Q3_K packs: gate / up in q3_k, down in q4_k): by default ForeignSwitchGLU reads them as stored through the grouped kqgmm
kernel (half2 decoders dp_q3k / dp_q2k, flag kqgmm-klow). Both are checked against the float64 math
on the dequantised GGUF bytes (fp16 roundings of the stored path). Metal only; small shapes (8 experts, 512 x 512)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_gguf as FG, foreign_kqgmm as KQ, foreign_linear as FL, foreign_pack as FP  # noqa: E402

from tests.weights import foreign_synth as SY  # noqa: E402
from tests import pack_ref  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

E, N, KD = 8, 512, 512


def _stack(tname, n, k, seed, scale):
    r = np.random.default_rng(seed)
    packs = []
    for _ in range(E):
        raw = SY.random_blocks(tname, n, k, r)
        SY.set_scales(tname, raw.reshape(n, k // 256, -1), r.uniform(0.2, 1.0, (n, k // 256)) * scale)
        packs.append(FG.to_pack(tname, raw, k))
    return FL.DevPack(packs), [pack_ref.dequant(p).astype(np.float64) for p in packs]


def _ref(wg, wu, wd, x, ids, K):
    xs, idn = np.array(x).astype(np.float64), np.array(ids)
    out = []
    for s in range(len(idn)):
        e = int(idn[s])
        a = (wg[e] @ xs[s // K]).astype(np.float16).astype(np.float64)
        b = (wu[e] @ xs[s // K]).astype(np.float16).astype(np.float64)
        h = (a / (1.0 + np.exp(-a)) * b).astype(np.float16).astype(np.float64)
        out.append(wd[e] @ h)
    return np.stack(out)


@pytest.mark.parametrize("gu", ["Q3_K", "Q2_K"])
def test_low_k_prefill_experts(monkeypatch, gu):
    (g, wg), (u, wu), (d, wd) = _stack(gu, N, KD, 1, 2e-3), _stack(gu, N, KD, 2, 2e-3), _stack("Q4_K", KD, N, 3, 1e-3)
    r = np.random.default_rng(7)
    T, K = 40, 4                                                                  # 160 slots > GATHER_MAX: the prefill branch
    x = mx.array(r.normal(0, 1.0, (T, KD)).astype(np.float16))
    ids = mx.array(r.integers(0, E, T * K).astype(np.uint32))
    calls = []
    real = KQ.KqGrouped.down
    monkeypatch.setattr(KQ.KqGrouped, "down", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    with mx.stream(mx.gpu):
        y = FL.ForeignSwitchGLU(g, u, d)(x.reshape(1, T, KD), ids.reshape(1, T, K))
        mx.eval(y)
    ref = _ref(wg, wu, wd, x, ids, K)
    got = np.array(y).astype(np.float64).reshape(ref.shape)
    err, top = np.abs(got - ref).max(), np.abs(ref).max()
    assert np.isfinite(got).all() and top > 0 and err <= 3e-3 * top + 1e-6, (err, top)
    assert any(calls), "kqgmm-klow: low-k experts take the grouped kernel"
