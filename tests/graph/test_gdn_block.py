"""gdn_block parity: the shared reference block == the plain per-step math, and mlx == torch through the same builder."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import block_math as BM
from kyojin_core.graph import gdn_block as GB
from kyojin_core.graph.ops import get_ops

NK, NV, DK, DV, CK, T = 2, 4, 8, 8, 4, 5


def _inputs():
    r = np.random.RandomState(0)
    C = 2 * NK * DK + NV * DV
    f = lambda *s: r.randn(*s).astype(np.float32)
    return dict(mixed=f(T, C), zz=f(T, NV * DV), g=-np.abs(f(T, NV)), beta=1 / (1 + np.exp(-f(T, NV, 1))), hist=f(CK - 1, C),
                S=f(NV, DK, DV) * .1, conv=f(C, CK) * .3, norm=np.abs(f(DV)) + .5)


def _run(o):
    a = {k: o.asarray(v) for k, v in _inputs().items()}
    kw = dict(conv_k=CK, n_k=NK, n_v=NV, dk=DK, dv=DV, eps=1e-6, norm=a["norm"], gate_act="silu")
    out, nh, S, *_ = GB.ref_step(o, a["mixed"], a["zz"], a["g"], a["beta"], a["hist"], a["S"], a["conv"], **kw)
    # plain composition (what each backend inlined before the shared block)
    ext = o.concat([a["hist"], a["mixed"]], 0)
    q, k, v = BM.gdn_qkv(o, BM.conv_silu(o, ext, o.cast_like(a["conv"], ext), T, CK), T, NK, NV, DK, DV)
    ref, S2 = BM.delta_rule(o, q, k, v, a["g"], a["beta"], a["S"])
    ref = BM.gated_rmsnorm(o, ref, a["zz"], a["norm"], 1e-6, "silu")
    n = o.to_numpy
    np.testing.assert_array_equal(n(out), n(ref))
    np.testing.assert_array_equal(n(S), n(S2))
    np.testing.assert_array_equal(n(nh), n(ext[-(CK - 1):]))
    return n(out), n(S), n(nh)


def test_torch_matches_plain_composition():
    _run(get_ops("torch"))


def test_mlx_matches_torch():
    pytest.importorskip("mlx.core")
    t, m = _run(get_ops("torch")), _run(get_ops("mlx"))
    for x, y in zip(t, m):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5)


def test_cuda_blocks_bind_the_served_layers():
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as M
    from kyojin_core.graph import gdn_layer as GL, gdn_serve as GS
    assert M.Backend.linear_attn_gdn is GS.gdn_mixer and M.Backend.linear_attn_kda is GS.kda_mixer
    cls = M.register()
    assert cls.gdn is GL.gdn and cls.gdn_batch is GL.gdn_batch
    assert cls.gdn_inplace is True and cls.delta_kernels is M.Backend.delta_kernels      # not hidden by the generic device backend's functional states


def test_history_verify_keeps_the_live_window():
    st = {"_R": 3}
    z = lambda shape, rec: torch.zeros(shape)
    assert GB.begin(st, 3, True, NK, NV, DK, DV, CK, z) is True and st["_hT"] == 3
    cv = torch.arange(2 * CK + 2, dtype=torch.float32).repeat(1, 2, 1)
    GB.live_window(cv, CK)
    assert torch.equal(cv[..., :CK], cv[..., -CK:])
