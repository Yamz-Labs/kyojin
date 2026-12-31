"""One gated-DeltaProduct call on the Triton kernel set over a state dict, through the common layer driver (graph/rec_rows): for the benches and the GPU tests."""
from types import SimpleNamespace

from kyojin_core.backends import gdp_triton
from kyojin_core.graph import rec_rows
from kyojin_core.graph.ops import get_ops

BE = SimpleNamespace(OPS=get_ops("torch"), rec=rec_rows.InPlaceRec)


def gdp(mixed, zz, a, b, state, **kw):
    return rec_rows.kernel_rows(BE, gdp_triton.KERNELS, (mixed, zz, a, b), state, **kw)


def gdp_sessions(mixed, zz, a, b, states, T, **kw):
    """None = the sessions do not fit one launch"""
    return rec_rows.one_launch(BE, gdp_triton.KERNELS, (mixed, zz, a, b), states, T, **kw)
