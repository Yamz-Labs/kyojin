"""Batch verify taps must follow the Stepper's aux rule: a 3-D aux value is returned with every stream ([T, S*D]),
not averaged over streams. A stream draft layer (hc=4) feeds those streams into its head."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3_5_moe")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402

D, HC, V, CAP = 8, 4, 16, 32


def _graph():
    return Graph("taps_flat", {}, ("tokens", "pos"), ("logits",), [
        Node("e", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed"}),
        Node("s", "expand_streams", ("e",), ("s",), {"hc": HC}),
        Node("c", "hc_collapse", ("s",), ("c",), {"hc": HC}),
        Node("h", "lm_head", ("c",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "head"}),
    ], {})


def _weights():
    rs = np.random.RandomState(9)
    return {"embed": mx.array(rs.normal(0, 0.2, (V, D)).astype(np.float32)),
            "head": mx.array(rs.normal(0, 0.1, (V, D)).astype(np.float32))}


def test_batch_verify_stream_taps_match_solo():
    import kyojin_core.backends.mlx_batch_decode as BD
    mx.set_default_device(mx.cpu)
    W, wget = _weights(), None
    wget = W.get

    def mk():
        return Stepper(Executor(_graph(), MLXBackend(), wget, new_state_fixed(CAP)), chunk=8, compile=False,
                       aux=("s",))
    lanes = [mk(), mk()]
    solo = mk()
    rows = [[8, 9, 10], [11, 12, 13]]
    BD.ROUNDS.COMPILE = False
    am, taps = BD.batch_verify(lanes, rows)
    assert taps is not None and len(taps) == 2
    for i, tr in enumerate(rows):
        a_s, t_s = solo.step(tr, rows="all", return_argmax=True)
        assert taps[i].shape == (3, HC * D), taps[i].shape
        assert t_s.shape == (3, HC * D), t_s.shape
        assert am[i] == a_s
        np.testing.assert_allclose(np.asarray(taps[i]), np.asarray(t_s), rtol=1e-5, atol=1e-5)
