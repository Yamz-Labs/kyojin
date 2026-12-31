# SPDX-License-Identifier: MIT
"""verify passes over 8 rows run at the next multiple of 8: one trace for 9..16 rows, the ids, taps, position and later rows of the eager stepper"""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.engine.stepper_ops import padded_rows  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from tests.tools.fixtures import tiny_family as tf  # noqa: E402

V, CAP = 40, 64


def _weights():
    rs, D = np.random.RandomState(4), tf.D
    a = lambda *s: mx.array(rs.normal(0, 0.3, s).astype(np.float32))  # noqa: E731
    W = {"embed.weight": a(V, D), "head.weight": a(V, D), "final_norm.weight": mx.ones(D)}
    for i in range(tf.NL):
        L = f"layers.{i}"
        W |= {f"{L}.attn_norm.weight": mx.ones(D), f"{L}.ffn_norm.weight": mx.ones(D), f"{L}.attn.q.weight": a(tf.NH * tf.HD, D),
              f"{L}.attn.k.weight": a(tf.NKV * tf.HD, D), f"{L}.attn.v.weight": a(tf.NKV * tf.HD, D), f"{L}.attn.o.weight": a(D, tf.NH * tf.HD),
              f"{L}.mlp.gate.weight": a(tf.FF, D), f"{L}.mlp.up.weight": a(tf.FF, D), f"{L}.mlp.down.weight": a(D, tf.FF)}
    return W


@pytest.fixture(scope="module")
def mk():
    W = _weights()
    g = lambda: tf.build({"model_type": "tiny", "rms_norm_eps": 1e-6, "num_hidden_layers": tf.NL, "vocab_size": V})  # noqa: E731
    return lambda compiled: Stepper(Executor(g(), MLXBackend(), W.get, new_state_fixed(CAP)), chunk=16, compile=compiled, aux=("l0.out",))


def test_one_program_serves_9_to_16_rows(mk):
    st, ref = mk(True), mk(False)
    ids = [int(x) for x in np.random.RandomState(1).randint(0, V, 60)]
    for s in (st, ref):
        s.prefill(ids[:20])
    for T, keep in ((9, 3), (12, 12), (16, 1), (11, 5)):
        got = []
        for s in (st, ref):
            n = s.n
            am, taps = s.step(ids[n:n + T], rows="all", return_argmax=True)
            assert s.n == n + T and len(am) == T and taps.shape[0] == T
            got.append((am, np.asarray(taps)))
            s.n = n + keep                                   # a rejected tail: the next pass writes over it
        assert got[0][0] == got[1][0]
        np.testing.assert_allclose(got[0][1], got[1][1], atol=1e-4)
    assert {k[0] for k in st.progs if k[0] > 8} == {16}
    assert st.step([5], return_argmax=True) == ref.step([5], return_argmax=True)


def test_width(mk):
    st = mk(True)
    assert [padded_rows(st, T) for T in (1, 8, 9, 16, 17, 25, 32, 33)] == [1, 8, 16, 16, 24, 32, 32, 33]
    st.n = CAP - 12                                          # no room for the extra rows: the pass keeps its own width
    assert padded_rows(st, 9) == 9
    st.n, st.max_rows = 0, 8
    assert padded_rows(st, 9) == 9
