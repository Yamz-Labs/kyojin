# SPDX-License-Identifier: MIT
"""NVFP4 expert stacks with one resident copy (prepare_tiles drops the stored bytes): calls past the decode row count stay on the tile GEMVs up to
TILE_SLOTS_PER_EXPERT routed slots per expert, and do not rebuild the stored stacks."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends import mlx_moe_experts as ME  # noqa: E402
from kyojin_core.graph import packed_experts as PX  # noqa: E402
from kyojin_core.weights.formats import E2M1  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
E = 4


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _stack(r, n, k):
    q = r.integers(0, 2 ** 32, (E, n, k // 8), dtype=np.uint64).astype(np.uint32)
    s = r.integers(0x30, 0x40, (E, n, k // 16), dtype=np.uint8)
    return PX.PackedExperts(mx.array(q), mx.array(s), "nvfp4", mx.array(r.uniform(0.5, 1.5, E).astype(np.float32) * 0.05))


def _dense(p):
    """float64 [E, N, K]: e2m1 nibble x e4m3 scale of 16 values x the expert's factor"""
    q, s = np.array(p.q), np.array(p.scales)
    nib = ((q[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(*q.shape[:2], -1)
    v = np.where(nib & 8, -1.0, 1.0) * np.asarray(E2M1, np.float64)[nib & 7]
    return v * np.repeat(np.array(mx.from_fp8(mx.array(s), mx.float32), np.float64), 16, axis=-1) * np.array(p.factor, np.float64)[:, None, None]


def _case(H, ff, T, k, act, ub=2, drop=True, seed=0):
    """(call, float64 reference); experts drawn with replacement: a row may take one twice"""
    r = np.random.default_rng(seed + H + T)
    gu, dn = _stack(r, 2 * ff, H), _stack(r, H, ff)
    G, D = _dense(gu), _dense(dn)
    assert ME.prepare_tiles(gu, dn, ub=ub, drop_stored=drop, act=act, beta=4.0, linear_beta=25.0, clamp=10.0 if act == "swiglu" else 0.0)
    x = (r.standard_normal((T, H)) * 0.3).astype(np.float16)
    sel, w = r.integers(0, E, (T, k)).astype(np.int32), r.uniform(0.1, 1.0, (T, k)).astype(np.float32)
    ref = np.zeros((T, H))
    for t in range(T):
        for j in range(k):
            y = G[sel[t, j]] @ x[t].astype(np.float64)
            a, b = y[:ff].astype(np.float16).astype(np.float64), y[ff:].astype(np.float16).astype(np.float64)
            if act == "situ":
                h = 4.0 * np.tanh(a / 4.0) / (1 + np.exp(-a)) * 25.0 * np.tanh(b / 25.0)
            else:
                if act == "swiglu":
                    a, b = np.minimum(a, 10.0), np.clip(b, -10.0, 10.0)
                h = a / (1 + np.exp(-a)) * b
            ref[t] += w[t, j] * (D[sel[t, j]] @ h.astype(np.float16).astype(np.float64))
    kw = dict(act=act, gate_up=gu, down=dn, n_expert=E, **(dict(beta=4.0, linear_beta=25.0) if act == "situ" else {}), **(dict(clamp=10.0) if act == "swiglu" else {}))
    return lambda: np.array(PX.run(ME.MlxPacked(), mx.array(x), mx.array(sel), mx.array(w), **kw).astype(mx.float32), np.float64), ref


def _spies(monkeypatch):
    """(slots of the calls the tile GEMVs took, rebuilds of the stored stacks)"""
    tiles, rebuilt, was_up, was_stored = [], [], ME.TileRows.gate_up, ME._stored

    def stored(gu, dn):
        if gu.q is None or dn.q is None:
            rebuilt.append(1)
        return was_stored(gu, dn)

    monkeypatch.setattr(ME.TileRows, "gate_up", lambda self, c, ids: (tiles.append(c.T * c.k), was_up(self, c, ids))[1])
    monkeypatch.setattr(ME, "_stored", stored)
    return tiles, rebuilt


def _near(got, ref):
    assert np.isfinite(got).all() and np.abs(got - ref).max() < 1e-2 * np.abs(ref).max(), np.abs(got - ref).max() / np.abs(ref).max()


# (H, ff, ub): whole chunk schedules, a ragged one (320 = 5 chunks), 4-unit blocks
@pytest.mark.parametrize("H,ff,ub", [(256, 128, 2), (320, 192, 2), (256, 128, 4)])
@pytest.mark.parametrize("act", ["swiglu", "silu", "situ"])
def test_one_resident_copy_many_rows_stays_on_the_tiles(monkeypatch, H, ff, ub, act):
    tiles, rebuilt = _spies(monkeypatch)
    for T, k in ((1, 2), (5, 2), (9, 2), (40, 3)):          # 40 x 3 on 4 experts: 30 slots an expert
        call, ref = _case(H, ff, T, k, act, ub)
        tiles.clear()
        _near(call(), ref)
        assert tiles == [T * k] and not rebuilt


def test_past_the_slots_per_expert_the_stored_stacks_are_rebuilt(monkeypatch):
    tiles, rebuilt = _spies(monkeypatch)
    monkeypatch.setattr(ME, "TILE_SLOTS_PER_EXPERT", 4)
    for T, on_tiles in ((8, True), (9, False)):               # 8 x 2 = 4 slots x 4 experts
        call, ref = _case(256, 128, T, 2, "swiglu")
        tiles.clear(), rebuilt.clear()
        _near(call(), ref)
        assert bool(tiles) == on_tiles and bool(rebuilt) != on_tiles
    monkeypatch.setattr(ME, "TILE_SLOTS_PER_EXPERT", 0)       # up to the decode row count the tiles serve whatever the slots
    call, ref = _case(256, 128, 8, 2, "swiglu")
    tiles.clear(), rebuilt.clear()
    _near(call(), ref)
    assert tiles and not rebuilt


def test_with_the_stored_bytes_resident_the_route_is_unchanged(monkeypatch):
    tiles, rebuilt = _spies(monkeypatch)
    for T, on_tiles in ((8, True), (9, False)):
        call, ref = _case(256, 128, T, 2, "swiglu", drop=False)
        tiles.clear()
        _near(call(), ref)
        assert bool(tiles) == on_tiles and not rebuilt
