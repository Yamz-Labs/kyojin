"""Routed experts whose down projection has k % 512 != 0 in a legacy 32-block / q8_0 type (Flash-Next UD-Q4_K_XL: q5_1 / q8_0 down experts, k = 640): decode (gather) and
prefill (grouped kqgmm) must run with the DEFAULT environment, inside mx.compile, and match the float64 math on the dequantised GGUF bytes. Metal only."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_gguf as FG, foreign_linear as FL, foreign_pack as FP, moe_tile as MT  # noqa: E402

from tests.weights import foreign_synth as SY  # noqa: E402
from tests import pack_ref  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

E, H, FF = 8, 512, 640


def _blocks(tname, n, k, r, scale):
    _, be, bb = SY.GF.TYPES_BY_NAME[tname]
    b = SY.random_blocks(tname, n, k, r).reshape(n, k // be, bb)
    SY.set_scales(tname, b, r.uniform(0.2, 1.0, (n, k // be)) * scale)
    return np.ascontiguousarray(b.reshape(n, -1))


def _stack(tname, n, k, seed, scale):
    r = np.random.default_rng(seed)
    packs = [FG.to_pack(tname, _blocks(tname, n, k, r, scale), k) for _ in range(E)]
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


@pytest.mark.parametrize("down", ["Q5_1", "Q8_0", "Q4_1", "Q5_0"])
@pytest.mark.parametrize("T", [2, 40])                                            # 8 slots: gather; 160 slots (> GATHER_MAX): grouped prefill
def test_partial_k_down_experts_default_env(monkeypatch, down, T):
    monkeypatch.delenv("KYOJIN_MOE_PARTIALK", raising=False)
    (g, wg), (u, wu), (d, wd) = _stack("Q4_K", FF, H, 1, 2e-3), _stack("Q4_K", FF, H, 2, 2e-3), _stack(down, H, FF, 3, 1e-3)
    r = np.random.default_rng(7)
    K = 4
    x = mx.array(r.normal(0, 1.0, (T, H)).astype(np.float16))
    ids = mx.array(r.integers(0, E, T * K).astype(np.uint32))
    mod = FL.ForeignSwitchGLU(g, u, d)
    with mx.stream(mx.gpu):
        y = mx.compile(lambda a, b: mod(a, b))(x.reshape(1, T, H), ids.reshape(1, T, K))
        mx.eval(y)
    ref = _ref(wg, wu, wd, x, ids, K)
    got = np.array(y).astype(np.float64).reshape(ref.shape)
    err, top = np.abs(got - ref).max(), np.abs(ref).max()
    assert np.isfinite(got).all() and top > 0 and err <= 3e-3 * top + 1e-6, (err, top)


@pytest.mark.skipif(not FL.nax_available(), reason="the tile product runs on the matrix unit")
@pytest.mark.parametrize("gate,up,down", [("Q8_0",) * 3, ("IQ2_XXS",) * 3, ("IQ2_XS",) * 3, ("IQ2_S",) * 3, ("IQ3_XXS",) * 3, ("IQ3_S",) * 3, ("IQ1_M",) * 3, ("Q4_0",) * 3,
                                          ("MXFP4",) * 3, ("Q8_0", "Q4_K", "IQ2_XXS"), ("IQ2_XXS", "IQ3_XXS", "Q8_0")])
@pytest.mark.parametrize("K", [4, 1])
def test_formats_without_a_register_fed_kernel_take_the_tile_product(monkeypatch, gate, up, down, K):
    """rows of 0 to T per expert, an expert nobody picked, stacks of three formats"""
    n = 768
    (g, wg), (u, wu), (d, wd) = _stack(gate, n, H, 1, 2e-3), _stack(up, n, H, 2, 2e-3), _stack(down, H, n, 3, 1e-3)
    r, T = np.random.default_rng(7), 480 // K
    x = mx.array((r.normal(0, 1.0, (T, H)) / max(1.0, 20 * np.abs(wg[0]).mean() * H ** 0.5)).astype(np.float16))
    ids = mx.array(np.where(r.random(T * K) < 0.5, 5, r.integers(0, E - 1, T * K)).astype(np.uint32))
    calls, real = [], MT.TileGrouped.down
    monkeypatch.setattr(MT.TileGrouped, "down", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    with mx.stream(mx.gpu):
        y = FL.ForeignSwitchGLU(g, u, d)(x.reshape(1, T, H), ids.reshape(1, T, K))
        mx.eval(y)
    ref = _ref(wg, wu, wd, x, ids, K)
    got = np.array(y).astype(np.float64).reshape(ref.shape)
    err, top = np.abs(got - ref).max(), np.abs(ref).max()
    assert calls and np.isfinite(got).all() and top > 0 and err <= 3e-3 * top + 1e-6, (err, top)
