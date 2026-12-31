"""KDA prompt rows (backends/mlx_kda.kda, T >= 64, 16-bit stream, the kda_nax scan): by default V1's kda_pf prework kernel (conv + silu + q / k L2 norm) and
norm-gate kernel replace the fp32 chains replace the fp32 chains. Two carried prompt chunks then one decode
row (the conv state and the recurrent state the prompt path leaves must serve the next call). Metal only; 4 heads of 128 (the kernels' head size)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

H, D, HID = 4, 128, 256


def _weights(seed=0):
    r = np.random.default_rng(seed)
    f16 = lambda a: mx.array(a.astype(np.float16))                                 # noqa: E731
    w = dict(qkv=f16(r.normal(0, HID ** -0.5, (3 * H * D, HID))), f_a=f16(r.normal(0, HID ** -0.5, (D, HID))), f_b=f16(r.normal(0, D ** -0.5, (H * D, D))),
             g_a=f16(r.normal(0, HID ** -0.5, (D, HID))), g_b=f16(r.normal(0, D ** -0.5, (H * D, D))), b=f16(r.normal(0, HID ** -0.5, (H, HID))),
             conv=f16(r.normal(0, 0.5, (3 * H * D, 4))), A_log=mx.array(np.log(r.uniform(1, 16, H)).astype(np.float32)),
             dt_bias=mx.array((r.normal(0, 1, H * D) * 0.5).astype(np.float32)), o_norm=f16(r.uniform(0.5, 1.5, D)), o=f16(r.normal(0, (H * D) ** -0.5, (HID, H * D))))
    xs = [f16(r.normal(0, 1, (T, HID))) for T in (96, 80, 1)]
    return w, xs


def _run(monkeypatch):
    from kyojin_core.ext.mlx import kda_pf as KP
    be = MLXBackend()
    w, xs = _weights()
    state, outs = {}, []
    calls = []
    real = KP.prework
    monkeypatch.setattr(KP, "prework", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    with mx.stream(mx.gpu):
        for x in xs:
            y = be.kda(x, heads=H, dk=D, dv=D, conv_k=4, eps=1e-5, state=state, lower_bound=-5.0, **w)
            mx.eval(y, state["hist"], state["S"])
            outs.append(np.array(y.astype(mx.float32)))
    return outs, np.array(state["hist"]), np.array(state["S"]), len(calls)


def test_kda_prompt_kernels_carry_state(monkeypatch):
    got, hist, S, n = _run(monkeypatch)
    assert n == 2                                                                  # the two prompt chunks take the kernels, the decode row does not
    for g in got:
        assert np.isfinite(g).all()
    assert hist.shape[0] == 3 and np.isfinite(S).all()                              # the conv state: the last 3 input rows
