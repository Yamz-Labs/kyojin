"""Routed experts at 9 to 100 rows: which route a call takes (every slot alone, or grouped by expert), and the same rows from both."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends import mlx_moe_experts as ME  # noqa: E402
from kyojin_core.ext.mlx import foreign_gguf as GF, foreign_kqnax as NX, foreign_linear as FL  # noqa: E402
from kyojin_core.ext.mlx.metal_nax import nax_available  # noqa: E402
from kyojin_core.graph import grouped_experts as GE, packed_experts as PX  # noqa: E402
from tests.weights.foreign_synth import random_blocks  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _sel(r, T, k, E):
    return mx.array(np.stack([r.permutation(E)[:k] for _ in range(T)]).astype(np.uint32))


def _spy(monkeypatch, cls):
    seen, was = [], cls.gate_up
    monkeypatch.setattr(cls, "gate_up", lambda self, c, *a: (seen.append(c.T * c.k), was(self, c, *a))[1])
    return seen


def _near(a, b, tol):
    a, b = (np.array(v.astype(mx.float32)) for v in (a, b))
    assert np.isfinite(b).all() and np.abs(a - b).max() <= tol * np.abs(b).max()


def _stack(fmt, n, k, E, seed):
    P = [GF.to_pack(fmt.upper(), random_blocks(fmt.upper(), n, k, np.random.default_rng(seed + e)), k) for e in range(2)]
    return FL.DevPack([P[e % 2] for e in range(E)])


@pytest.mark.parametrize("fmt,first,std", [("q4_k", FL.MIN_GROUPED, 84), ("q5_k", FL.MIN_GROUPED, 196), ("q2_k", FL.MIN_GROUPED, 3.8), ("q6_k", FL.GATHER_MAX + 1, 398),
                                           ("q3_k", FL.GATHER_MAX + 1, 12.6)])
def test_block_formats_go_grouped_from_their_own_number_of_slots(monkeypatch, fmt, first, std):
    """std: of the random blocks' weights, so the hidden rows stay near 1"""
    E, k, r = 16, 4, np.random.default_rng(0)
    sw = FL.ForeignSwitchGLU(_stack(fmt, 512, 512, E, 1), _stack(fmt, 512, 512, E, 5), _stack(fmt, 512, 512, E, 9))
    assert sw.slots_max == first - 1
    rows = _spy(monkeypatch, FL.SwitchRows)
    for T in ((first - 1) // k, -(-first // k)):
        x, sel = mx.array(r.standard_normal((T, 512)).astype(np.float32) / (22 * std)).astype(mx.float16), _sel(r, T, k, E)
        rows.clear()
        got = sw(x, sel)
        assert bool(rows) == (T * k < first)
        with monkeypatch.context() as m:
            m.setattr(FL.ForeignSwitchGLU, "slots_max", 1 << 20 if T * k >= first else 0)
            want = FL.run_switch(sw, x, sel)
        _near(got.reshape(T * k, -1), want.reshape(T * k, -1), 3e-2)


@pytest.mark.parametrize("E,k", [(128, 4), (512, 10)])
def test_mxfp4_slots_go_grouped_past_a_share_of_the_experts(monkeypatch, E, k):
    if not nax_available():
        pytest.skip("needs the matrix unit")
    r = np.random.default_rng(1)
    mk = lambda n, w: PX.PackedExperts(mx.array(r.integers(0, 2 ** 32, (E, n, w // 8), dtype=np.uint32)), mx.array(r.integers(118, 122, (E, n, w // 32), dtype=np.uint8)), "mxfp4")
    up, down, most = mk(256, 256), mk(256, 256), max(160, 5 * E // 8)
    rows, grouped = _spy(monkeypatch, ME.StoredRows), _spy(monkeypatch, NX.PackedGrouped)
    run = lambda x, sel, w: PX.run(ME.MlxPacked(), x, sel, w, act="relu2_clamp", gate_up=up, down=down, clamp=16.0, n_expert=E)
    for T in (most // k, most // k + 1):
        x = mx.array(r.standard_normal((T, 256)).astype(np.float32) * 0.05).astype(mx.bfloat16)
        sel, w = _sel(r, T, k, E), mx.array(r.random((T, k), dtype=np.float32))
        rows.clear(), grouped.clear()
        got = run(x, sel, w)
        assert (bool(rows), bool(grouped)) == ((True, False) if T * k <= most else (False, True))
        with monkeypatch.context() as m:
            m.setattr(NX.PackedGrouped, "few", classmethod(lambda cls, c: T * k <= most))
            if T * k <= most:
                m.setattr(ME.StoredRows, "takes", staticmethod(lambda c: False))
            _near(got, run(x, sel, w), 2e-2)


def test_the_tiles_of_a_few_rows_fit_their_bound():
    r = np.random.default_rng(2)
    for _ in range(200):
        E, tile, pairs = int(r.integers(1, 300)), int(r.integers(1, 65)), int(r.integers(1, 500))
        n = np.bincount(r.integers(0, r.integers(1, E + 1), pairs), minlength=E)
        assert int(-(-n // tile).sum()) <= GE.tiles_most(pairs, tile, E) <= pairs // tile + E
