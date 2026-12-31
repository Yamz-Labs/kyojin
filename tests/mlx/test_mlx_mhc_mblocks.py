"""mlx_mhc_fused decode site layout change that must not change a bit:
- launch A gate-row blocks (mblocks): the M mix rows of a column slice over MB threadgroups, same column -> lane mapping and reduction order per row.
Every output (residual s, layer_in, pre, post, comb) must equal the MB = 1 form."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)

from kyojin_core.backends import mlx_mhc_fused as MF  # noqa: E402
from kyojin_core.graph import hc_fused as HF  # noqa: E402


def _case(T, hc, H, seed):
    rng = np.random.default_rng(seed)
    M, K = (2 + hc) * hc, hc * H
    f = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))
    return dict(x=(f(T, hc, H)).astype(mx.float16), out0=f(T, H).astype(mx.float16), post0=mx.abs(f(T, hc)), comb0=mx.abs(f(T, hc, hc)) / hc,
                pre_in=mx.abs(f(T, hc)), fn=f(M, K) * 0.02, base=f(M) * 0.1, scale=mx.abs(f(3)), nw=(1 + 0.1 * f(H)).astype(mx.float16))


def _site(c, hc, ext):
    kw = dict(hc=hc, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=20, eps_mode="inside", norm_w=c["nw"], norm_eps=1e-6)
    if ext:
        kw["pre_in"] = c["pre_in"]
    outs = MF.hc_residual_pre(c["x"], c["post0"], c["out0"], c["comb0"], c["fn"], c["base"], c["scale"], **kw)
    outs = outs + MF.hc_pre(c["x"], c["fn"], c["base"], c["scale"], **kw) + MF.hc_gates(c["x"], c["fn"], c["base"], c["scale"], **{k: kw[k] for k in ("hc", "eps", "hc_eps", "magnitude", "iters", "eps_mode")})
    mx.eval(*outs)
    return [np.array(o) for o in outs]


@pytest.mark.parametrize("T,hc,H", [(1, 4, 5120), (4, 4, 1024), (8, 4, 512), (1, 2, 768), (2, 8, 256)])
@pytest.mark.parametrize("ext", [False, True])
def test_site_layout_bit_identical(monkeypatch, T, hc, H, ext):
    c = _case(T, hc, H, seed=T * 100 + hc)
    M = (2 + hc) * hc
    monkeypatch.setattr(HF, "mblocks", lambda M_, NS, T_: 1)
    ref = _site(c, hc, ext)
    for mb in [d for d in range(1, M + 1) if M % d == 0]:
        monkeypatch.setattr(HF, "mblocks", lambda M_, NS, T_, mb=mb: mb)
        got = _site(c, hc, ext)
        for a, b in zip(got, ref):
            assert np.array_equal(a, b, equal_nan=True), (T, hc, H, ext, mb)


def test_mblocks_rule():
    assert HF.mblocks(24, 20, 1) == 12 and HF.mblocks(24, 20, 8) == 3
    for M, NS, T in ((24, 1, 1), (8, 16, 1), (80, 8, 2), (24, 64, 8)):
        mb = HF.mblocks(M, NS, T)
        assert M % mb == 0 and (mb == 1 or (M // mb >= 2 and T * NS * mb <= 512))
