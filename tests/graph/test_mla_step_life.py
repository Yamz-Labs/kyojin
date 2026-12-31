"""Memory plan of one latent-attention call: its step (query, key lists, masks) dies when the call returns, for every key store, without a gc pass. A store
function that closes over the step it is set on makes a cycle: about 1 GiB of a 6K-row prompt then waited for the garbage collector."""
import gc
import weakref

import numpy as np
import pytest

from kyojin_core.graph import mla_state as ST
from kyojin_core.graph.mla_forward import MlaStep
from tests.graph.test_mla_forward import NpOps

class Ops(NpOps):
    def arange_like(self, n, ref): return np.arange(n)
    def allow_mask(self, sel, S): return sel


H, T, R, P, VD = 2, 6, 8, 4, 3


def _put(kind, o, s, lat, kpe):
    pos = np.arange(T)
    if kind == "static":
        return ST.StaticMlaKV({}).fill(o, s, np.concatenate([lat, kpe], -1), 0, R)
    if kind == "fixed":
        st = ST.FixedMlaKV(32)
        st.ops = o
    elif kind == "cat":
        st = ST.CatKV(o, {}, pos, R)
    else:
        st = ST.MlaKV()
        st.ops = o
    st.put(o, s, lat, kpe, pos)


@pytest.mark.parametrize("kind", ["grow", "cat", "static", "fixed"])
def test_a_step_dies_with_its_call(kind):
    rng, o = np.random.default_rng(0), Ops()
    f = lambda *d: rng.standard_normal(d).astype(np.float32)  # noqa: E731
    s = MlaStep(o, f(1, H, T, R), f(1, H, T, P), f(H, R, R), f(H, VD, R), 1.0)
    s.q, s.sel, s.window, s.sinks = f(T, H, R + P), None, 0, None
    _put(kind, o, s, f(T, R), f(T, P))
    assert s.dense(0, None)[2].shape[1] == R
    alive = weakref.ref(s)
    gc.disable()
    try:
        del s
        assert alive() is None, "the step is held by a reference cycle"
    finally:
        gc.enable()
