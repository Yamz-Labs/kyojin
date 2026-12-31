"""Routed experts of 2 .. UNION_ROWS rows (the chained union election): one decode per shared expert, the one-row kernel's bits for an expert only one row picked."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
M = pytest.importorskip("kyojin_core.ext.mlx.moe")
S = pytest.importorskip("kyojin_core.ext.mlx.metal_src")

from tests.mlx.moe_ref import MoeUnfused  # noqa: E402
from tests.mlx.test_moe_wide_gather import _stack  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the gather kernels run on the Metal stream only")
E, TOPK, H, F = 64, 6, 1280, 768


@pytest.fixture(scope="module")
def stacks():
    ks = [2, 3, 3, 2, 2, 3, 2, 2] * (E // 8)
    return _stack(H, F, ks, 1), _stack(H, F, ks, 2), _stack(F, H, ks, 3)


def inputs(ids, seed=0):
    r = np.random.default_rng(seed)
    w = r.uniform(0.1, 1.0, ids.shape)
    return mx.array((r.standard_normal((len(ids), H)) * 2).astype(np.float16)), mx.array(ids.astype(np.int32)), mx.array((w / w.sum(-1, keepdims=True)).astype(np.float32))


def shared_ids(rows, seed=0):
    """neighbour rows share half of their experts"""
    r = np.random.default_rng(seed)
    out = [r.choice(E, TOPK, replace=False)]
    for _ in range(rows - 1):
        keep = out[-1][:TOPK // 2]
        out.append(r.permutation(np.concatenate([keep, r.choice(np.setdiff1d(np.arange(E), keep), TOPK - len(keep), replace=False)])))
    return np.stack(out)


@pytest.mark.parametrize("rows", [2, 3, 4, 5, 8, 9, 16, 32])
@pytest.mark.parametrize("wpre", [False, True])
def test_chain_has_the_bits_of_the_separate_launches(stacks, monkeypatch, rows, wpre):
    x, ids, w = inputs(shared_ids(rows))
    m = M.MoeGather(*stacks, TOPK, wpre=wpre, union=True)
    got = []
    for chain in (True, False):
        monkeypatch.setattr(M, "CHAIN", chain)
        got.append(np.array(m(x, ids, w)))
    assert np.array_equal(*got)
    ref = np.array(MoeUnfused(*stacks, TOPK)(x, ids, w).astype(mx.float32))
    assert np.abs(got[0] - ref).max() < 1e-3 * np.abs(ref).max()


def test_over_the_union_cap_the_slices_match_the_reference(stacks):
    x, ids, w = inputs(shared_ids(M.S.UNION_ROWS + 8))
    got = np.array(M.MoeGather(*stacks, TOPK, union=True)(x, ids, w))
    ref = np.array(MoeUnfused(*stacks, TOPK)(x, ids, w).astype(mx.float32))
    assert got.shape == ref.shape and np.abs(got - ref).max() < 1e-3 * np.abs(ref).max()


@pytest.mark.parametrize("rows", [2, 4, 8])
def test_unshared_row_keeps_its_solo_bits(stacks, rows):
    ids = np.random.default_rng(3).permutation(E)[:rows * TOPK].reshape(rows, TOPK)
    x, ids, w = inputs(ids)
    m = M.MoeGather(*stacks, TOPK, union=True)
    m.pin_rows = 1                                                     # one k-split for every row count
    y, solo = np.array(m(x, ids, w)), [np.array(m(x[r:r + 1], ids[r:r + 1], w[r:r + 1]))[0] for r in range(rows)]
    assert np.array_equal(y, np.stack(solo))


def test_concurrent_union_chains_on_one_layer(stacks):
    """calls in flight together never mix their arrivals: each equals the call alone"""
    m = M.MoeGather(*stacks, TOPK, union=True)
    calls = [inputs(shared_ids(2 + 3 * i % 17, i), i) for i in range(21)]
    ref = [np.array(m(*c)) for c in calls]
    for _ in range(8):
        ys = [m(*c) for c in calls]
        mx.eval(ys)
        assert all(np.array_equal(np.array(y), r) for y, r in zip(ys, ref))


def test_a_layer_keeps_one_lot_of_counters(stacks):
    """one for each row count slowed a whole server ten times (moe.CTR_SET_ROWS); shared by all row counts it is zero again after every call"""
    m, alone = M.MoeGather(*stacks, TOPK, union=True), M.MoeGather(*stacks, TOPK, union=True)
    lots, own = [], m._ctr_set
    m._ctr_set = lambda *a: lots.append(own(*a)) or lots[-1]
    for rows in (1, 8, 3, 9, 2, 16, 8, 32, 5):
        c = inputs(shared_ids(rows, rows), rows)
        assert np.array_equal(np.array(m(*c)), np.array(alone(*c)))
    assert set(m._ctrs) == {0, 1} and len(lots) == 2 * 6 and not any(np.array(q).any() for q in lots)


def test_row_counts_do_not_pile_up_arrays(stacks, monkeypatch):
    """the parameter arrays are one lot for all layers and a bounded number of row counts, and a lot that was dropped is made again with the same bits"""
    monkeypatch.setattr(M, "_PLANS", {})
    layers = [M.MoeGather(*stacks, TOPK, union=True) for _ in range(2)]

    def kept():
        return sum(isinstance(v, mx.array) for P in M._PLANS.values() for v in P.values())

    calls = {rows: inputs(shared_ids(rows, rows), rows) for rows in range(1, 33)}
    first, held = {}, []
    for rows, c in calls.items():
        first[rows] = np.array(layers[0](*c))
        assert np.array_equal(np.array(layers[1](*c)), first[rows])
        held.append(kept())
    assert held[M.PLANS_KEPT - 1] == held[-1] == 9 * M.PLANS_KEPT
    for rows in (1, 2, 16, 32, 1):
        assert np.array_equal(np.array(layers[0](*calls[rows])), first[rows])
    assert kept() == 9 * M.PLANS_KEPT


def test_shared_calls_split_k_less():
    """2 to 8 rows split k only to shorten a long slice; one row and a pinned split keep the one-row rule"""
    import types

    def split(rows, kin, nout, pin=None):
        kt, nt = kin // 16, nout // 16
        fake = types.SimpleNamespace(topk=4, pin_rows=pin, nproj=2, tgk_gu=None, tgk_dn=None, g=types.SimpleNamespace(kt=kt, nt=nt, blocks=nt // 8, kin=kin, nout=nout),
                                     d=types.SimpleNamespace(kt=nt, nt=kt, blocks=kt // 8, kin=nout, nout=kin))
        P = M.MoeGather._params(fake, rows)
        return P["tgu"], P["tdn"]
    assert {split(r, 2048, 1792) for r in (2, 3, 4, 8)} == {(1, 1)}
    assert split(2, 5120, 2304) == (2, 1)
    assert split(1, 2048, 1792) == split(8, 2048, 1792, pin=1) == tuple(M.pick_tgk(kt, b * n, 1) for kt, b, n in ((128, 14, 8), (112, 16, 4)))
    assert all(M.shared_tgk(kt, t) <= t for kt in (32, 160, 161, 320, 1024) for t in (1, 2, 4, 8))


@pytest.mark.parametrize("rows", [5, 8, 9, 16, 32])
def test_the_width_of_a_union_pass_does_not_change_the_bits(stacks, monkeypatch, rows):
    """one decode applied to 4 or to 8 rows at once: every member keeps its own accumulator. Every row picks the same experts (the most members a call has)"""
    x, ids, w = inputs(np.tile(shared_ids(1), (rows, 1)))
    got, sources, real = [], {4: [], 8: []}, M._kernel
    for width in (4, 8):
        def built(key, *, name, source, width=width, **kw):                # MLX keeps a kernel's library by its name: one name a width
            text = source() if callable(source) else source
            sources[width].append(text)
            return real((key, width), name=f"{name}_w{width}", source=text, **kw)
        monkeypatch.setattr(M, "_kc", {})
        monkeypatch.setattr(M, "_kernel", built)
        monkeypatch.setattr(S, "_UNION_PASS", width)
        got.append(np.array(M.MoeGather(*stacks, TOPK, union=True)(x, ids, w)))
    assert sources[4] and sources[4] != sources[8]                          # the two widths are two programs
    assert np.array_equal(*got)
