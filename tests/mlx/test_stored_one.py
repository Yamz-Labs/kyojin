"""One or two rows by a dense GGUF matrix read as stored (ext/mlx/stored_one): the float64 product of the stored weights for every format, split and height, a
row's bits do not depend on the rows beside it, the input cast and the gate of an MLP inside the launch change nothing, a group gives the bits of its members."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_gguf as GF, foreign_linear as FL, foreign_metal as FM, kernels as KN, stored_one as S1  # noqa: E402
from kyojin_core.graph.stored_route import one_pair, one_pair_glu, one_row_shape, one_rows  # noqa: E402
from kyojin_core.weights.stored_rows import _concat_rows_exact  # noqa: E402
from tests import pack_ref  # noqa: E402
from tests.weights.foreign_synth import random_blocks  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
FMTS = ("q4_k", "q4_0", "iq4_nl", "q8_0", *FM.FORMATSK)


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _pack(fmt, n, k, seed=0):
    return GF.to_pack(fmt.upper(), random_blocks(fmt.upper(), n, k, np.random.default_rng(seed)), k)


def _x(r, k, seed=1):
    return mx.array(np.random.default_rng(seed).standard_normal((r, k)).astype(np.float16))


def _bits(y):
    return np.array(y).view(np.uint16)


@pytest.mark.parametrize("fmt", FMTS)
@pytest.mark.parametrize("n,k", [(70, 5120), (33, 8192), (9, 512), (18, 17408)])
def test_matches_float64(fmt, n, k):
    p = _pack(fmt, n, k)
    d, x, w = FL.DevPack(p), _x(2, k), pack_ref.dequant(p).astype(np.float64)
    ref = np.array(x).astype(np.float64) @ w.T
    y = S1.gemv(d, x)
    size = np.abs(np.array(x).astype(np.float64)) @ np.abs(w).T
    assert (np.abs(np.array(y).astype(np.float64) - np.clip(ref, -65504, 65504)) <= 6e-4 * np.abs(ref) + 2e-6 * size + 6e-8).all()
    assert np.array_equal(_bits(y[:1]), _bits(S1.gemv(d, x[:1]))) and np.array_equal(_bits(y[1:]), _bits(S1.gemv(d, x[1:])))
    if one_rows(fmt, k):
        assert d.route(1) == "_one" and np.array_equal(_bits(d.apply(x[:1])), _bits(y[:1]))


@pytest.mark.parametrize("fmt", ["q4_k", "q6_k", "q8_0"])
@pytest.mark.parametrize("xt", [mx.bfloat16, mx.float32, mx.float16])
def test_the_cast_inside_is_the_cast_before(fmt, xt):
    d, x = FL.DevPack(_pack(fmt, 64, 2048)), _x(1, 2048).astype(mx.float32).astype(xt)
    ref = d.apply(x.astype(mx.float16))
    assert d.cf_ok(1) and np.array_equal(_bits(d.cf_run(x, mx.float16)), _bits(ref)) and mx.array_equal(d.cf_run(x, mx.float32), ref.astype(mx.float32))


@pytest.mark.parametrize("fmt", ["q5_k", "q6_k", "q8_0"])
@pytest.mark.parametrize("k", [2048, 8192])
def test_group_and_gate_are_the_products_of_the_members(fmt, k):
    import mlx.nn as nn
    ps = [_pack(fmt, 96, k, s) for s in (1, 2)]
    whole, x = FL.DevPack(_concat_rows_exact(ps)), _x(1, k) * 0.05
    g, u = whole.apply_split(x, [0, 96, 192])
    for p, y in zip(ps, (g, u)):
        assert np.array_equal(_bits(FL.DevPack(p).apply(x)), _bits(y))
    got = whole._one(x, glu=True)
    assert mx.array_equal(got, mx.compile(lambda a, b: nn.silu(a) * b)(g, u)) and mx.abs(got).max() > 0


@pytest.mark.parametrize("fmt", ["q4_k", "q6_k", "q3_k", "iq3_s", "q8_0"])
@pytest.mark.parametrize("k", [2048, 4096])
def test_three_rows_and_their_gate_are_each_the_row_alone(fmt, k):
    d, x = FL.DevPack(_pack(fmt, 192, k)), _x(3, k) * 0.05
    assert [d.route(r) == "_one" for r in (1, 2, 3, 4)] == [True, True, True, False]
    for glu in (False, True):
        y = d._one(x, glu=glu)
        assert mx.array_equal(y, mx.concatenate([d._one(x[i:i + 1], glu=glu) for i in range(3)])) and mx.abs(y).max() > 0


@pytest.mark.parametrize("fmt", ["q4_k", "q4_0", "q5_k", "q6_k", "q3_k", "q2_k", "q8_0"])
@pytest.mark.parametrize("n,k", [(96, 2048), (40, 4096)])
def test_a_slot_of_two_expert_stacks_is_the_product_of_its_expert(fmt, n, k):
    ps = [[_pack(fmt, n, k, 10 * s + e) for e in range(3)] for s in range(2)]
    if fmt in ("q4_k", "q4_0"):                                                     # one scale per expert
        for s in ps:
            for e, p in enumerate(s):
                p.gscale = 2.0 ** -e
    a, b = (FL.DevPack(s) for s in ps)
    x, at, ids = _x(2, k), [0, 0, 1, 1], [2, 0, 1, 2]
    args = x, mx.array(at, dtype=mx.uint32), mx.array(ids, dtype=mx.uint32)
    y = S1.gather_pair(a, b, *args)
    for s in range(8):
        want = S1.gemv(FL.DevPack(ps[s // 4][ids[s % 4]]), x[at[s % 4]:at[s % 4] + 1])
        assert np.array_equal(_bits(y[s]), _bits(want[0])), s
    if one_pair(fmt, k, 4):
        assert np.array_equal(_bits(a.gather_pair_raw(b, *args)), _bits(y))
    for limit, act in ((None, None), (2.0, None), (None, ("situ", 1.5, 0.75))):     # the activation in the launch = the launch behind it
        for c in (1.0, 30.0):
            y = S1.gather_pair(a, b, x * c, *args[1:])
            assert np.array_equal(_bits(S1.gather_pair(a, b, x * c, *args[1:], FL.glu_element(limit, act))), _bits(FL.glu_rows(y, 4, n, limit, act)))


@pytest.mark.parametrize("fmt,down", [("q4_k", "q6_k"), ("q6_k", "q4_k"), ("q8_0", "q8_0"), ("iq4_xs", "iq4_xs"), ("iq2_xxs", "q4_k")])
@pytest.mark.parametrize("rows", [1, 2])
def test_an_expert_block_is_its_separate_launches_to_the_last_bit_of_the_activation(fmt, down, rows, monkeypatch):
    """gate | up in one launch, the activation in one launch: within one fp16 step of the activation on the separate products, and the block that follows from it"""
    H, N, E = 2048, 512, 6
    stack = lambda f, n, k, s: FL.DevPack([_pack(f, n, k, s + e) for e in range(E)])
    sw = FL.ForeignSwitchGLU(stack(fmt, N, H, 0), stack(fmt, N, H, 50), stack(down, H, N, 100))
    x, ids = _x(rows, H) * 0.00002, mx.array([[0, 3, 5, 1], [2, 3, 4, 0]][:rows], dtype=mx.uint32)
    calls, real = [], FL.DevPack.gather_pair_raw
    monkeypatch.setattr(FL.DevPack, "gather_pair_raw", lambda *a: calls.append("pair") or real(*a))
    both = FL.S1.gather_pair
    monkeypatch.setattr(FL.S1, "gather_pair", lambda *a: calls.append("glu" if len(a) == 6 else "one") or both(*a))
    got = sw(x, ids)
    assert calls == (["glu"] if one_pair_glu(fmt, H, 4 * rows) else ["pair"] + ["one"] * one_pair(fmt, H, 4 * rows))
    flat, at = ids.reshape(-1), KN.slot_rows(4 * rows, 4)[0]              # not mx.repeat: of one row it is a view of one element, and the plain K gather reads its inputs raw
    if one_pair(fmt, H, 4 * rows):
        a, b = (mx.concatenate([S1.gemv(d.expert(int(e)), x[int(r):int(r) + 1]) for e, r in zip(flat, at)]) for d in (sw.g, sw.u))
    else:
        a, b = sw.g.gather(x, at, flat), sw.u.gather(x, at, flat)
    step = lambda v: np.array(mx.view(v, mx.int16)).astype(np.int32)
    h, one = sw._glu(a, b), FL.glu_rows(mx.concatenate([a, b]), 4 * rows, N, sw.limit, sw.act_kind)
    assert np.abs(step(h) - step(one)).max() <= 1
    want = sw.d.gather(one, mx.arange(4 * rows, dtype=mx.uint32), flat)
    assert np.array_equal(_bits(got.reshape(-1, H)), _bits(want)) and mx.isfinite(want).all() and mx.abs(want).max() > 0


@pytest.mark.parametrize("lo,hi", [(-1, 1), (-8, -4), (-14, -8), (4, 40)])
def test_the_activation_of_one_launch_is_exact_in_the_tail_of_the_gate(lo, hi):
    rng = np.random.default_rng(3)
    a, b = rng.uniform(lo, hi, (8, 512)).astype(np.float16), (rng.uniform(1, 4, (8, 512))).astype(np.float16)
    got = np.array(FL.glu_rows(mx.array(np.concatenate([a, b])), 8, 512, None)).astype(np.float64)
    A = a.astype(np.float64)
    want = A / (1 + np.exp(-A)) * b
    assert (np.abs(got - want) <= 6e-4 * np.abs(want) + 6e-8).all()


def test_shape_leaves_few_idle_lanes():
    for fmt in ("q4_k", "q6_k", "q8_0", "q2_k"):
        for k in range(256, 20480, 256):
            ks, pf, work = one_row_shape(fmt, k)
            assert ks in (1, 2, 4) and 1 <= pf <= 5 and work >= 1.0
            assert k <= 2048 or not one_rows(fmt, k) or work <= 2.0
    assert one_rows("fp8", 4096) == one_rows("nvfp4", 4096) == 0 and one_rows("iq4_xs", 8192) == 0
    assert (one_rows("q2_k", 8192), one_rows("q2_k", 12288), one_rows("q4_k", 5120), one_rows("q4_k", 6656)) == (2, 1, 2, 0)


def test_the_activation_joins_the_pair_launch_for_few_slots_of_one_simdgroup_rows():
    assert one_pair_glu("q4_k", 2048, 8) and one_pair_glu("q4_k", 2048, 16)
    assert not one_pair_glu("q4_k", 2048, 64) and one_pair("q4_k", 2048, 64)
    assert not one_pair_glu("q4_k", 4096, 8) and not one_pair_glu("iq4_xs", 2048, 8)
