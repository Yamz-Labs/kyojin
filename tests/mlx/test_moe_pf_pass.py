"""MoE prefill pass sizing (a call up to PASS_CAP rows is one pass over the expert banks)."""
import pytest

mx = pytest.importorskip("mlx.core")


def test_calls_split_only_above_the_pass_cap():
    from kyojin_core.ext.mlx import moe_prefill as MP

    pf = MP.MoePrefill.__new__(MP.MoePrefill)                  # pass sizing only: no stacks, no kernel
    seen = []
    pf.fused = False
    pf.run = lambda x, ids, wts: seen.append(x.shape[0]) or x
    for rows in (3000, MP.PASS_CAP, 2 * MP.PASS_CAP + 5):
        pf(mx.zeros((rows, 1)), mx.zeros((rows, 1), dtype=mx.int32), mx.zeros((rows, 1)))
    assert MP.PASS_CAP == 8192                                  # 16384-row passes panicked the Ultra
    assert seen == [3000, 8192, 8192, 8192, 5]
