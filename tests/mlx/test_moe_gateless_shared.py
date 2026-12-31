"""Non-gated routed experts (act relu2_clamp@C, MXFP4 up | down stacks) run through the shared packed-expert op: the same bits as the former separate
gather_qmm path (reference below), sorted and unsorted slots, bf16 and fp16."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends import mlx_moe_experts as ME  # noqa: E402
from kyojin_core.graph.packed_experts import PackedExperts  # noqa: E402

E, K, F, KTOP, C = 32, 256, 512, 4, 7.0


def _stack(n, kk, seed):
    mx.random.seed(seed)
    w = (mx.random.normal((E, n, kk)) * 0.05).astype(mx.bfloat16)
    q, s = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
    mx.eval(q, s)
    return PackedExperts(q, s, "mxfp4")


def _old(x, sel, w, up, down):
    """the former mlx_moe_qmm_ops.apply_experts, verbatim"""
    T, k = sel.shape
    idx = sel.astype(mx.uint32)
    srt, order = T * k >= ME.SORT_MIN, None
    qmm = lambda st, a, i, s_: mx.gather_qmm(a, st.q, st.scales, rhs_indices=i, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=s_)
    if srt:
        flat = idx.reshape(-1)
        order = mx.argsort(flat)
        idx = flat[order]
        xe = x[order // k][:, None, :]
    else:
        xe = x[:, None, None, :]
    h = ME.relu2_clamp(qmm(up, xe, idx, srt), C)
    y = qmm(down, h, idx, srt).astype(mx.float32)
    y = y[:, 0, :][mx.argsort(order)].reshape(T, k, -1) if order is not None else y[:, :, 0, :]
    return (y * w.astype(mx.float32)[:, :, None]).sum(1).astype(x.dtype)


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="gather_qmm mxfp4 on the GPU")
@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("T", [1, 4, 40, 300])
def test_gateless_experts_bit_identical(dt, T):
    up, down = _stack(F, K, 1), _stack(K, F, 2)
    mx.random.seed(T)
    x = mx.random.normal((T, K)).astype(dt)
    sel = mx.array(np.stack([np.random.default_rng(i).permutation(E)[:KTOP] for i in range(T)]).astype(np.int32))
    w = mx.softmax(mx.random.normal((T, KTOP)), axis=-1)
    got = MLXBackend()._moe_experts(x, sel, w, act=f"relu2_clamp@{C:g}", n_expert=E, up=up, down=down)
    ref = _old(x, sel, w, up, down)
    mx.eval(got, ref)
    assert got.dtype == x.dtype
    assert np.array_equal(np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32)))
