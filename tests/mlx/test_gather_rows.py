"""ext/mlx/gather_rows: the gathered MXFP4 product gives the bits of mx.gather_qmm, with and without the clamped ReLU2 in the same launch."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_moe_experts as ME          # noqa: E402
from kyojin_core.ext.mlx import gather_rows as GR               # noqa: E402

@pytest.fixture(autouse=True)
def _gpu():
    """tests/mlx/conftest.py runs this directory on the CPU: these compare Metal kernels"""
    if not mx.metal.is_available():
        pytest.skip("Metal kernel")
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev)


@pytest.mark.parametrize("n,k", [(256, 768), (768, 1024), (128, 256)])
@pytest.mark.parametrize("act", [None, "relu2_clamp"])
def test_gather_rows_bit_equal(n, k, act):
    E, T, K = 6, 5, 3
    mx.random.seed(n + k)
    q, s = mx.quantize(mx.random.normal((E, n, k)) * 0.2, group_size=32, bits=4, mode="mxfp4")[:2]
    x = (mx.random.normal((T, k)) * 3).astype(mx.bfloat16)
    ids = mx.array(np.random.default_rng(0).integers(0, E, T * K).astype(np.uint32))
    rows = mx.array((np.arange(T * K) // K).astype(np.uint32))
    ref = mx.gather_qmm(x[rows][:, None, :], q, s, rhs_indices=ids, transpose=True, group_size=32, bits=4, mode="mxfp4")[:, 0]
    if act:
        ref = ME.relu2_clamp(ref, 16.0)
    assert GR.takes(n, k)
    got = GR.gather(x, rows, ids, q, s, n, k, act, 16.0)
    assert got.dtype == mx.bfloat16
    assert mx.array_equal(got, ref)


@pytest.mark.parametrize("n,k", [(768, 4096), (68, 2304), (4, 12288)])
def test_long_rows_have_the_bits_of_mlx(n, k):
    mx.random.seed(k)
    q, s = mx.quantize(mx.random.normal((4, n, k)) * 0.2, group_size=32, bits=4, mode="mxfp4")[:2]
    x = (mx.random.normal((10, k)) * 3).astype(mx.bfloat16)
    ids, rows = mx.array(np.arange(10, dtype=np.uint32)[::-1] % 4), mx.array(np.arange(10, dtype=np.uint32))
    assert GR.takes_long(n, k, 10) and not GR.takes_long(n, k, 40) and not GR.takes_long(n, 1024, 10)
    ref = mx.gather_qmm(x[:, None, :], q, s, lhs_indices=rows, rhs_indices=ids, transpose=True, group_size=32, bits=4, mode="mxfp4")[:, 0]
    assert mx.array_equal(GR.gather(x, rows, ids, q, s, n, k, rows=1), ref)


@pytest.mark.parametrize("n,k", [(256, 768), (64, 1024)])
@pytest.mark.parametrize("act", [None, "relu2_clamp"])
@pytest.mark.parametrize("rows", [2, 3, 5, 8, 9, 16, 27])
def test_rows_that_share_an_expert_keep_the_bits_of_their_own_launch(n, k, act, rows):
    """`shared`: one decode for the slots of an expert, 1 to `rows` of them"""
    rng, top = np.random.default_rng(rows + k), 6
    q = mx.array(rng.integers(0, 2 ** 32, (12, n, k // 8), dtype=np.uint32))
    s = mx.array(rng.integers(120, 130, (12, n, k // 32), dtype=np.uint8))
    x = mx.array(rng.standard_normal((rows, k)).astype(np.float32)).astype(mx.bfloat16)
    ids = np.stack([np.concatenate([[3], rng.permutation([e for e in range(12) if e != 3])[:top - 1]]) for _ in range(rows)]).astype(np.uint32)       # expert 3 in every row
    tok = mx.array(np.repeat(np.arange(rows, dtype=np.uint32), top))
    ids = mx.array(ids.reshape(-1))
    alone, got = (GR.gather(x, tok, ids, q, s, n, k, act, 16.0, shared=v) for v in (False, True))
    assert mx.array_equal(got, alone) and mx.abs(got).max() > 0


def test_more_slots_than_the_mask_holds_decode_alone():
    rng, rows, top = np.random.default_rng(1), 27, 20
    q = mx.array(rng.integers(0, 2 ** 32, (24, 64, 96), dtype=np.uint32))
    s = mx.array(rng.integers(120, 130, (24, 64, 24), dtype=np.uint8))
    x = mx.array(rng.standard_normal((rows, 768)).astype(np.float32)).astype(mx.bfloat16)
    ids, tok = mx.array(np.concatenate([rng.permutation(24)[:top] for _ in range(rows)]).astype(np.uint32)), mx.array(np.repeat(np.arange(rows, dtype=np.uint32), top))
    assert rows * top > GR.SHARED_SLOTS
    assert mx.array_equal(GR.gather(x, tok, ids, q, s, 64, 768, shared=True), GR.gather(x, tok, ids, q, s, 64, 768))


@pytest.mark.parametrize("n,k", [(768, 4096), (64, 1024), (128, 6144)])
@pytest.mark.parametrize("rows", [2, 3, 8, 17])
def test_long_rows_that_share_an_expert_have_the_bits_of_mlx(n, k, rows):
    """the product back of a routed block (`takes_shared`): one row of x a slot, expert 3 in every row of the batch"""
    rng, top = np.random.default_rng(rows + k), 4
    q = mx.array(rng.integers(0, 2 ** 32, (8, n, k // 8), dtype=np.uint32))
    s = mx.array(rng.integers(120, 130, (8, n, k // 32), dtype=np.uint8))
    x = mx.array(rng.standard_normal((rows * top, k)).astype(np.float32)).astype(mx.bfloat16)
    ids = np.stack([np.concatenate([[3], rng.permutation([0, 1, 2, 4, 5, 6, 7])[:top - 1]]) for _ in range(rows)]).astype(np.uint32)
    ids, slot = mx.array(ids.reshape(-1)), mx.array(np.arange(rows * top, dtype=np.uint32))
    assert GR.takes_shared(n, k, rows, rows * top)
    ref = mx.gather_qmm(x[:, None, :], q, s, lhs_indices=slot, rhs_indices=ids, transpose=True, group_size=32, bits=4, mode="mxfp4")[:, 0]
    got = GR.gather(x, slot, ids, q, s, n, k, shared=True)
    assert mx.array_equal(got, ref) and mx.abs(got).max() > 0


def test_only_long_rows_of_a_few_row_batch_take_the_shared_product_back():
    assert not GR.takes_shared(768, 768, 8, 80) and not GR.takes_shared(768, 4096, 1, 10)
    assert not GR.takes_shared(768, 4096, GR.SHARED_ROWS + 1, 90) and not GR.takes_shared(768, 4096, 8, GR.SHARED_SLOTS + 8)
