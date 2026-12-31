"""MLA-DSA projections under the row-exact verify scope (mlx_exact_rows.scope): a row of a 2..8 row block keeps its T=1 bits.

The block's fp8 activation fake-quant (q_a -> q_b, kv, o_b) turns a 1-ulp row-count difference of a linear (GEMV vs GEMM) into whole fp8 steps:
on ds41 the first attention block's output differed by 1.3 % mean rel between a T=1 step and a 5-row verify with a bitwise-equal input
(mac_verify_bisect --engine, --exact), ~5 % top-1 flips at the logits, so greedy spec != plain."""
import pytest

mx = pytest.importorskip("mlx.core")


def _chain(x, wa, wb, nw):
    from kyojin_core.backends.mlx_mla_dsa import _apply_lin_fq8, _rms_norm
    return _apply_lin_fq8(_rms_norm(_apply_lin_fq8(x, wa), nw, 1e-6), wb)


@pytest.mark.parametrize("shape", [(5, 1024), (1, 5, 1024)])
def test_verify_rows_keep_t1_bits(shape):
    from kyojin_core.backends import mlx_exact_rows as XR
    with mx.stream(mx.cpu):
        mx.random.seed(0)
        x = (mx.random.normal(shape) * 0.5).astype(mx.float16)
        wa = (mx.random.normal((1536, 1024)) * 1024 ** -0.5).astype(mx.float16)
        wb = (mx.random.normal((2048, 1536)) * 1536 ** -0.5).astype(mx.float16)
        nw = mx.ones((1536,), dtype=mx.float16)
        rows = x.reshape(-1, 1024)
        t1 = [_chain(rows[i:i + 1].reshape((1,) * (len(shape) - 1) + (1024,)), wa, wb, nw).reshape(-1) for i in range(rows.shape[0])]
        with XR.scope():
            blk = _chain(x, wa, wb, nw).reshape(rows.shape[0], -1)
        for i, r in enumerate(t1):
            assert mx.array_equal(blk[i], r).item(), i


def test_prefill_rows_untouched():
    """more than 8 rows is a prompt chunk: never split (the scope only covers verify blocks)"""
    from kyojin_core.backends import mlx_mla_dsa as M
    assert M._solo_rows(mx.zeros((9, 4))) is False and M._solo_rows(mx.zeros((1, 1, 4))) is False
