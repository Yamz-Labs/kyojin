"""Generic hyper-connection blocks (hc_gates / hc_collapse / hc_residual+comb / row_select) on MLX CPU vs numpy; DS4.1 graph wiring (no GPU, no model)."""
import os
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backend import get_backend  # noqa: E402

PATH = os.environ.get("KYOJIN_MLX_PATH", os.path.expanduser("~/work/ink2wt_f2"))
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(PATH, "kyojin_mlx")), reason="kyojin_mlx tree not found (KYOJIN_MLX_PATH)")
os.environ.setdefault("KYOJIN_MLX_PATH", PATH)
sg = lambda v: 1 / (1 + np.exp(-v))


def cos(a, b):
    a, b = np.float64(a).ravel(), np.float64(b).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_mhc_gates_collapse_residual_cpu():
    with mx.stream(mx.cpu):
        be, r = get_backend("mlx"), np.random.default_rng(0)
        T, hc, D, iters = 3, 4, 32, 5
        x = r.standard_normal((T, hc, D)).astype(np.float32)
        fn = (r.standard_normal(((2 + hc) * hc, hc * D)) * 0.05).astype(np.float32); base = r.standard_normal((2 + hc) * hc).astype(np.float32); scale = np.array([.5, .7, .9], np.float32)
        eps, hce = 1e-6, 1e-6
        pre, post, comb = be.hc_gates(mx.array(x), hc=hc, eps=eps, hc_eps=hce, magnitude=2.0, iters=iters, fn=mx.array(fn), base=mx.array(base), scale=mx.array(scale))
        flat = x.reshape(T, -1); m = (flat / np.sqrt((flat ** 2).mean(-1, keepdims=True) + eps)) @ fn.T
        rp = sg(m[:, :hc] * scale[0] + base[:hc]) + hce; rq = 2 * sg(m[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
        c = (m[:, 2 * hc:].reshape(T, hc, hc) * scale[2] + base[2 * hc:].reshape(hc, hc)); c = np.exp(c - c.max(-1, keepdims=True)); c = c / c.sum(-1, keepdims=True) + hce
        c = c / (c.sum(-2, keepdims=True) + hce)
        for _ in range(iters - 1):
            c = c / (c.sum(-1, keepdims=True) + hce); c = c / (c.sum(-2, keepdims=True) + hce)
        assert cos(pre, rp) > 0.99999 and cos(post, rq) > 0.99999 and cos(comb, c) > 0.99999
        col = np.array(be.hc_collapse(mx.array(x), pre, hc=hc))
        assert cos(col, (rp[..., None] * x).sum(1)) > 0.99999
        assert np.allclose(np.array(be.hc_collapse(mx.array(x), None, hc=hc)), x[:, 0])             # identity pre
        y = r.standard_normal((T, D)).astype(np.float32)
        out = np.array(be.hc_residual(mx.array(x), post, mx.array(y), comb))
        ref = np.array(post)[..., None] * y[:, None, :] + (np.array(comb)[..., None] * x[:, :, None, :]).sum(1)
        assert cos(out, ref) > 0.99999
        assert np.array(be.row_select(mx.array(x), "last")).shape == (1, hc, D) and np.array(be.row_select(mx.array(x), "all")).shape == (T, hc, D)


def test_ds41_graph_wiring():
    from kyojin_core.graph import build
    from tests.graph.test_builders_hf import _load
    c, names = _load("ds41")
    g = build({"model_type": "deepseek_v41"} | c, names)
    byid = {n.id: n for n in g.nodes}
    assert byid["l0.cattn"].ins == ("x0",) and byid["l0.cffn"].ins[1] == "l0.pre_attn"            # layer 0 identity pre; ffn consumes the attn pre
    assert byid["l1.cattn"].ins[1] == "l0.pre_ffn"                                               # next layer consumes the previous ffn pre
    last = max(int(n.id.split(".")[0][1:]) for n in g.nodes if n.id[0] == "l" and "." in n.id)
    assert byid["hc_final"].ins == ("xr", f"l{last}.pre_ffn") and "head_rows" in g.inputs
