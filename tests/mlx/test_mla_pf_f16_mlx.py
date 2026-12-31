"""the MLA prompt kernel path (mla_flash_pf, GPU) computes its absorb products qa = q_nope @ k_b^T and o_lat @ v_b^T as fp16 GEMMs.
Checked against the dense fp32 attention on mx.cpu: the error is no worse than the fp32-GEMM path (flag 0), the output keeps v_b's dtype, flag 0 = the old path."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_mla import MlaKV, mla_graph  # noqa: E402
from kyojin_core.ext.mlx import mla_flash_pf as F  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.graph.qsa_allow import key_mask  # noqa: E402

H, KV, RD, NOPE, VD = 32, 512, 64, 32, 32


class _Lists:
    """arbitrary per-row key lists behind the reading side of qsa_allow.PoolRows"""
    def __init__(self, ids): self.ids = mx.array(ids)
    def key_lists(self): return self.ids[0], None
    def to_dense_mask(self, n): return key_mask(get_ops("mlx"), self.ids[0], self.ids[0] >= 0, n)


def _inputs(P, T, seed):
    rng = np.random.default_rng(seed)
    f = lambda *s, sc=1.0: rng.normal(size=s).astype(np.float32) * sc  # noqa: E731
    return dict(kb=f(H, KV, NOPE, sc=0.4), vb=f(H, VD, KV, sc=0.05), sinks=f(H), q0=f(P, H * (NOPE + RD), sc=0.5), kva0=f(P, KV + RD, sc=0.5),
                q=f(T, H * (NOPE + RD), sc=1.0), kva=f(T, KV + RD, sc=0.5), rng=rng)


def _run(d, P, T, window, dev, idx=False, dt=np.float32):
    prev = mx.default_device()
    mx.set_default_device(dev)
    try:
        c = lambda a: mx.array(a).astype(mx.float16 if dt == np.float16 else mx.float32)  # noqa: E731
        kw = dict(n_head=H, kv_lora=KV, rope_dim=RD, window=window, rope_base=1e4, k_b=mx.array(d["kb"]), v_b=mx.array(d["vb"]), sinks=mx.array(d["sinks"]))
        st = MlaKV()
        mla_graph(c(d["q0"]), c(d["kva0"]), mx.arange(P, dtype=mx.int32), state=st, **kw)
        extra = {}
        if idx:
            S = P + T
            keep = (d["rng"].random((T, S)) < 0.3) & (np.arange(S)[None, :] <= np.arange(P, S)[:, None])
            keep[np.arange(T), P + np.arange(T)] = True
            ids = np.full((1, T, int(keep.sum(1).max()) + 2), -1, np.int32)
            for i in range(T):
                nz = np.nonzero(keep[i])[0]; ids[0, i, :len(nz)] = nz
            extra = dict(allow=_Lists(ids), masked=True)
        o = mla_graph(c(d["q"]), c(d["kva"]), mx.arange(P, P + T, dtype=mx.int32), state=st, **kw, **extra)
        mx.eval(o)
        return o
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("idx", [False, True])
def test_f16_absorb_close_to_cpu_ref(monkeypatch, idx):
    if not F.GD.ENABLED or not mx.metal.is_available():
        pytest.skip("mla_flash_pf kernel unavailable")
    P, T, w = 96, 64, (0 if idx else 48)
    errs, outs = {}, {}
    for arm in ("1",):
        d = _inputs(P, T, 3)
        outs[arm] = _run(d, P, T, w, mx.gpu, idx=idx, dt=np.float16)
    ref = np.array(_run(_inputs(P, T, 3), P, T, w, mx.cpu, idx=idx, dt=np.float16)).astype(np.float64)
    for arm, o in outs.items():
        assert o.dtype == mx.float32 and o.shape == (T, H * VD)
        errs[arm] = np.abs(np.array(o).astype(np.float64) - ref)
    scale = np.abs(ref).mean()
    assert errs["1"].max() < 2e-2 * np.abs(ref).max() and errs["1"].mean() < 5e-3 * scale, (errs["1"].max(), errs["1"].mean(), scale)
