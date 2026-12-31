"""Routed EXL3 experts planned on the device (ext/mlx/moe_rows): the block table, the route rule, and the result against the fp32 pass."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.engine import moe_policy as P  # noqa: E402
from kyojin_core.ext.mlx import metal_nax as NX, moe as M, moe_prefill as MP, moe_rows as MR  # noqa: E402
from tests.mlx.test_moe_wide_gather import _stack  # noqa: E402

E, TOPK = 12, 3


@pytest.fixture(autouse=True)
def gpu():
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _call(rows, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.permutation(E - 2)[:TOPK] for _ in range(rows)]).astype(np.int32)              # the last two experts get no row
    return ids, rng.random((rows, TOPK)).astype(np.float32)


@pytest.mark.parametrize("rows,heights", [(1, (16,)), (9, (16,)), (40, (32, 16)), (40, (64, 32, 16)), (300, (64, 32, 16)), (300, (64,)), (300, (32, 16))])
def test_plan_sorts_the_pairs_and_puts_every_row_in_one_block(rows, heights):
    ids, w = _call(rows)
    flat = ids.reshape(-1)
    *out, tabs = MR.plan(mx.array(flat), mx.array(w.reshape(-1)), E, TOPK, heights)
    tok, ids_s, wts_s, inv, cum, roff = (np.array(v) for v in out)
    order, counts = np.argsort(inv), np.bincount(flat, minlength=E)      # the pairs of one expert come in any order: a row of a product does not see the others
    assert sorted(inv.tolist()) == list(range(flat.size)) and (np.diff(ids_s) >= 0).all()
    assert (ids_s == flat[order]).all() and (tok == order // TOPK).all() and (wts_s == w.reshape(-1)[order]).all()
    assert (np.diff(cum) == counts).all() and (roff[:E] == cum[:E]).all() and (roff[E:] == cum + flat.size).all()
    seen = np.zeros((E, rows + heights[0]), int)
    for h, tab in zip(heights, (np.array(t) for t in tabs)):
        used = tab[tab != 0xffffffff]
        assert (tab[len(used):] == 0xffffffff).all() and (np.diff(used.astype(np.int64)) > 0).all()                 # a table has no hole; its blocks go by expert
        for e, at in ((int(v) >> 16, (int(v) & 0xffff) * 16) for v in used):
            left = int(counts[e]) - at
            assert left > 0 and (h == heights[0] and left > h or next(q for q in reversed(heights) if q >= left) == h)      # the smallest block that holds the last rows
            seen[e, at:min(at + h, int(counts[e]))] += 1
    assert all((seen[e] == (np.arange(seen.shape[1]) < counts[e])).all() for e in range(E))


def test_a_table_has_room_for_the_worst_routing():
    for rows, experts, topk in ((4096, 384, 6), (33, 128, 8), (300, 12, 3), (65, 64, 4)):
        P_ = rows * topk
        for heights in ((64, 32, 16), (32, 16), (16,)):
            caps = MR.block_caps(P_, experts, heights)
            for k, least in enumerate((*(h + 1 for h in heights[1:]), 1)):
                n = min(experts, P_ // least)                               # as many experts as can be left with a last block of this height, the other rows in full blocks of one
                assert caps[k] >= n + ((P_ - n * least) // heights[0] if k == 0 else 0)


@pytest.mark.parametrize("bits", [(3,), (4,), (2, 3)])
@pytest.mark.parametrize("rows", [9, 32, 300])
def test_error_against_fp32_is_that_of_the_fp16_products(bits, rows):
    if not NX.site_on("1"):
        pytest.skip("no matmul2d")
    ks = [bits[e % len(bits)] for e in range(E)]
    g, u, d = _stack(512, 256, ks, 1), _stack(512, 256, ks, 2), _stack(256, 512, ks, 3)
    m = M.MoeGather(g, u, d, TOPK, limit=1e30)
    ids, w = (mx.array(v) for v in _call(rows))
    x = (mx.random.normal((rows, 512), key=mx.random.key(5)) * 0.1).astype(mx.float16)
    ref, half = (np.array(MP.MoePrefill(m, prec=p, fused=False)(x, ids, w)).astype(np.float64) for p in ("f32", "f16"))
    err = lambda y: np.linalg.norm(np.array(y).astype(np.float64) - ref) / np.linalg.norm(ref)
    pf = MP.MoePrefill(m, fused=True)
    got = [MR.run(pf, x, ids, w, shapes, split) for shapes in (MR.SHAPES, MR.SHAPES[1:], *((s,) for s in MR.SHAPES)) for split in (False, True)]
    print(bits, rows, "fp16 products", err(half), "blocks", [err(y) for y in got])
    assert np.isfinite(ref).all() and all(err(y) < 1.1 * err(half) for y in got)
    assert all(mx.array_equal(got[0], y) for y in got[1:])                                          # the heights of the blocks and one launch a bitrate are launch choices, not rounding ones


def test_route_follows_the_pairs_per_expert():
    t = P.MoeCostTable(96, 0.0, 256, 1024, 4, 96, sliced=True, share_min=P.MLX_SHARE_MIN)
    way = lambda *a, **k: P.choose_moe_path(*a, t, **k)
    assert P.rows_per_expert(1, 8, 128) == pytest.approx(1.0) and P.rows_per_expert(4096, 8, 128) == pytest.approx(256.0)
    assert way(32, 8, 128) == way(16, 4, 32) == "prefill" and way(16, 8, 128) != "prefill" and way(32, 8, 256) != "prefill"
    assert way(8, 8, 16) != "prefill" and way(32, 4, 32, exact=True) == "grouped"                       # few rows share their decode already
    assert [len(MR.shapes_for(r)) for r in (9, 32, 33, 64, 65, 4096)] == [1, 1, 2, 2, 3, 3]


def test_a_row_exact_scope_keeps_the_decode_launches(monkeypatch):
    from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts as X
    monkeypatch.setattr(NX, "site_on", lambda s: True)
    monkeypatch.setattr(X, "PIN_ROWS", None)
    assert X._policy_table().share_min == P.MLX_SHARE_MIN
    monkeypatch.setattr(X, "PIN_ROWS", 1)
    assert X._policy_table().share_min == 0.0
