"""graph/mla_state.decode_route / store_decode and graph/mla_forward.mla_dense / decode_attend over fake OpTables (no framework)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.graph import mla_forward as F
from kyojin_core.graph.mla_state import decode_route, store_decode
from tests.graph.test_mla_forward import NpOps


def _sel(rows=1, k=4):
    return SimpleNamespace(top_p=np.zeros((rows, k)), k=k)


@pytest.mark.parametrize("T,allow,window,device_pos,want", [
    (1, None, 0, False, "full"), (1, None, 32, False, "window"), (8, None, 0, True, "full"), (2, None, 32, True, "window"),
    (2, None, 0, False, None), (9, None, 0, True, None), (1, _sel(), 0, False, "sparse"), (3, _sel(3), 0, False, "sparse"),
    (3, _sel(2), 0, True, None), (3, [_sel(), _sel(), _sel()], 0, False, "sparse"), (3, [_sel()], 0, True, None),
    (1, _sel(k=3), 0, True, None), (1, _sel(k=128), 0, True, None), (1, np.ones((1, 9), bool), 0, True, None),
])
def test_decode_route(T, allow, window, device_pos, want):
    assert decode_route(T, allow, window, device_pos) == want


class StoreOps:
    def __init__(self, capturing):
        self.log, self._capturing = [], capturing

    def capturing(self): return self._capturing
    def positions(self, allow, pos, T, n): return list(range(20, 20 + T))
    def last_pos(self, pa): return pa[-1]
    def store_grow(self, state, extra): self.log.append(("grow", extra))
    def store_write(self, state, pa): self.log.append(("write", pa, state["n"]))
    def absorb_q(self, q_nope): return "qa"

    def decode_kernel(self, kind, qa, q_pe, state, pa, allow, sinks, scale, window):
        self.log.append(("kernel", kind, qa, state["n"]))
        return "o_lat"


@pytest.mark.parametrize("capturing", [False, True])
def test_store_decode_order_and_row_counter(capturing):
    """growth and writes come before the kernel; a captured graph neither grows the store nor moves its row counter"""
    o, state = StoreOps(capturing), {"n": 18}
    assert store_decode(o, "full", np.zeros((3, 2, 4)), None, None, None, 0, None, 1.0, state) == "o_lat"
    pa = [20, 21, 22]
    if capturing:
        assert o.log == [("write", pa, 18), ("kernel", "full", "qa", 18)] and state["n"] == 18
    else:
        assert o.log == [("grow", 5), ("write", pa, 18), ("kernel", "full", "qa", 23)] and state["n"] == 23


class TileOps(NpOps):
    def __init__(self, tile):
        super().__init__()
        self.tile = tile

    def dense_tile(self, T, H, K): return self.tile


@pytest.mark.parametrize("each", [False, True])
@pytest.mark.parametrize("window", [0, 4])
@pytest.mark.parametrize("rows", [1, 7])
def test_mla_dense_is_tile_invariant(window, rows, each):
    """the same [T, H * vd] for any query tile, with a per-row or a shared ([1, K]) allow mask, and the direct reference"""
    rng = np.random.default_rng(4)
    H, T, K, R, VD = 2, 7, 11, 5, 3
    f = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    qa, lat, v_b, qpe, kpe = f(1, H, T, R), f(K, R), f(H, VD, R), f(1, H, T, 0), f(K, 0)
    qpos, kpos = np.arange(K - T, K), np.arange(K)
    allow = rng.random((rows, K)) > 0.3
    allow[:, K - T] = True
    sc = np.einsum("thr,sr->ths", qa[0].transpose(1, 0, 2), lat)
    vis = (kpos[None] <= qpos[:, None]) & allow & ((qpos[:, None] - kpos[None] < window) if window else True)
    vis_h = vis[:, None, :]
    sc = np.where(vis_h, sc, -np.inf)
    sc = np.where(vis_h.any(-1, keepdims=True), sc, 0.0)                       # no visible key: excluded from the comparison below
    p = np.exp(sc - sc.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    want = np.einsum("ths,sr,hvr->thv", p, lat, v_b).reshape(T, -1)
    seen = vis.any(-1)
    for tile in (1, 3, T):
        o = TileOps(tile)
        o.absorb_each_tile = each
        got = F.mla_dense(o, qa, qpe, lat, kpe, qpos, kpos, window, allow, None, 1.0, v_b)
        np.testing.assert_allclose(got[seen], want[seen], rtol=1e-4, atol=1e-5)
