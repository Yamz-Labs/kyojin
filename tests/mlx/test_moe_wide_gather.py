"""Wide routed-MoE gather (K = 48..100 verify rows, top-8 = 384..800 pairs, above MAX_PAIRS = 256): the wide plan kernels and the
KYOJIN_MOEFUSE union path agree with the per-expert MoeUnfused reference and with the narrow (<= 256 pair) calls."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
M = pytest.importorskip("kyojin_core.ext.mlx.moe")
S = pytest.importorskip("kyojin_core.ext.mlx.metal_src")

from tests.mlx.moe_ref import MoeUnfused  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="the gather kernels run on the Metal stream only")

E, TOPK, H, F = 128, 8, 256, 128


def _stack(kin, nout, ks, seed):
    r = np.random.default_rng(seed)
    kt, nt = kin // 16, nout // 16
    words, off, sus, svs = [], [0], [], []
    for K in ks:
        tr = r.integers(-32768, 32768, (kt, nt, 16 * K), dtype=np.int16)
        sus.append((r.choice([-1.0, 1.0], kin) * r.uniform(0.5, 1.5, kin)).astype(np.float16))
        svs.append((r.choice([-1.0, 1.0], nout) * r.uniform(0.5, 1.5, nout)).astype(np.float16))
        w = np.ascontiguousarray(tr).view("<u4").reshape(-1)
        words.append(w)
        off.append(off[-1] + len(w))
    return M.Stack(mx.array(np.concatenate(words)), mx.array(np.array(off, "<u4")), mx.array(np.array(ks, "u1")),
                   mx.array(np.stack(sus)), mx.array(np.stack(svs)), kt, nt, "mul1")


@pytest.fixture(scope="module")
def stacks():
    ks = [2, 3, 3, 2, 2, 3, 2, 2] * (E // 8)
    return _stack(H, F, ks, 1), _stack(H, F, ks, 2), _stack(F, H, ks, 3)


def _inputs(T):
    r = np.random.default_rng(T)
    ids = mx.array(np.stack([r.choice(E, TOPK, replace=False) for _ in range(T)]).astype(np.int32))
    w = r.uniform(0.1, 1.0, (T, TOPK))
    wts = mx.array((w / w.sum(-1, keepdims=True)).astype(np.float32))
    x = mx.array((r.standard_normal((T, H)) * 2).astype(np.float16))
    return x, ids, wts


def _rel(a, ref):
    a, ref = a.astype(mx.float32), ref.astype(mx.float32)
    return float(mx.abs(a - ref).max().item()) / float(mx.abs(ref).max().item())


@pytest.mark.parametrize("fuse", [0, 2])
@pytest.mark.parametrize("T", [48, 64, 100])
def test_wide_gather_matches_reference(stacks, monkeypatch, T, fuse):
    """> 256 pairs in one call: no assert on the union path, the plan places every pair, same result as the reference."""
    monkeypatch.setattr(M, "MOEFUSE", fuse)
    monkeypatch.setattr(S, "HALF_ROWS", 0)                      # fp32 row FMAs: the wide and narrow calls then match bit for bit
    g, u, d = stacks
    x, ids, wts = _inputs(T)
    assert T * TOPK > M.MAX_PAIRS
    moe = M.MoeGather(g, u, d, TOPK)
    got = moe(x, ids, wts, max_pairs=M.MAX_PAIRS_BIG)
    c = 25 if T == 100 else 16                                  # equal chunks (<= 32 rows): the k-split follows the row count, a ragged tail would differ
    narrow = mx.concatenate([moe(x[i:i + c], ids[i:i + c], wts[i:i + c]) for i in range(0, T, c)], 0)
    ref = MoeUnfused(g, u, d, TOPK)(x, ids, wts)
    mx.eval(got, narrow, ref)
    assert got.shape == ref.shape
    assert _rel(got, ref) < 1e-3
    assert mx.array_equal(got, narrow).item() or _rel(got, narrow) < 1e-6


def test_wide_call_beyond_max_pairs_still_asserts(stacks):
    g, u, d = stacks
    x, ids, wts = _inputs(48)
    with pytest.raises(AssertionError):
        M.MoeGather(g, u, d, TOPK)(x, ids, wts)


def test_k32_small_plan_bit_identical(stacks):
    """256 pairs stay on the small plan kernel: raising only the call cap changes no bit."""
    g, u, d = stacks
    x, ids, wts = _inputs(32)
    moe = M.MoeGather(g, u, d, TOPK)
    a, b = moe(x, ids, wts), moe(x, ids, wts, max_pairs=M.MAX_PAIRS_BIG)
    mx.eval(a, b)
    assert M.MAX_PAIRS == 256 and M.MAX_PAIRS_BIG == 1024
    assert mx.array_equal(a, b).item()


def test_gather_step_single_call_k100():
    E3 = pytest.importorskip("kyojin_core.backends.mlx_exl3")
    cls = E3.Exl3MlxExperts
    assert cls.gather_step(8) >= 100 and cls.pf_rows(128, 8) == max(cls.PF_MIN, M.MAX_PAIRS // 8 + 1)


def test_over_big_cap_still_asserts(stacks):
    g, u, d = stacks
    x, ids, wts = _inputs(160)
    with pytest.raises(AssertionError):
        M.MoeGather(g, u, d, TOPK)(x, ids, wts, max_pairs=M.MAX_PAIRS_BIG)
