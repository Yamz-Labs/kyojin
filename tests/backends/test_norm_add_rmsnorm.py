# SPDX-License-Identifier: MIT
"""x + rmsnorm(y) and the rmsnorm of that sum as one launch (prompt rows of a 16-bit stream): when the span is taken, and the kernel bit for bit against
the launches it replaces."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import pattern_plan, span_fns  # noqa: E402
from kyojin_core.graph.program import Span, compile_program  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402

H, F = torch.float16, torch.float32


def _span(reads_post=False, **post):
    nodes = [Node("p", "rmsnorm", ("y",), ("yn",), {"eps": 1e-5, **post}, {"weight": "wp"}), Node("a", "add", ("x", "yn"), ("r",)),
             Node("n", "rmsnorm", ("r",), ("z",), {"eps": 1e-6}, {"weight": "wn"})]
    g = Graph("t", {}, ("x", "y"), ("r", "z", *(("yn",) if reads_post else ())), nodes)
    (s,) = compile_program(g, [(n, b, span_fns.FNS[n]) for n, b in pattern_plan.PATTERNS if n == "norm_add_rmsnorm"]).steps
    assert isinstance(s, Span)
    return s


# half: run_batch's 16-bit rule (None: Executor). wide: the residual the launch stores, None = the nodes run one by one
@pytest.mark.parametrize("half,x,y,graph,wide", [(None, H, H, {}, False), (None, F, H, {}, None), (None, F, F, {}, None), (False, H, H, {}, None), (True, F, H, {}, True),
                                                 (True, H, H, {}, True), (True, F, F, {}, None), (None, H, H, {"split": 2}, None), (None, H, H, {"reads_post": True}, None)])
def test_the_span_is_taken_on_a_16_bit_stream_only(half, x, y, graph, wide):
    seen, s = [], _span(**graph)
    be = NS(_cur_half=half, norm_add_rmsnorm=lambda x, y, w, *, eps, offsets, wide: seen.append((w, eps, offsets, wide)) or ("R", "Z"))
    out = s.fn(be, s, {"x": torch.zeros(9, 4, dtype=x), "y": torch.zeros(9, 4, dtype=y)}, str.upper, {})
    assert out == (None if wide is None else {"r": "R", "z": "Z"})
    assert seen == ([] if wide is None else [(["WP", "WN"], [1e-5, 1e-6], [0.0, 0.0], wide)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dt", (H, F))
@pytest.mark.parametrize("T,C", [(1, 6656), (40, 6656), (2048, 4096), (9, 2880)])
def test_the_launch_has_the_bits_of_the_ones_it_replaces(T, C, dt):
    G = pytest.importorskip("kyojin_core.backends.cuda.glue_triton")
    g = torch.Generator("cuda").manual_seed(T)
    r = lambda *s: torch.randn(*s, generator=g, device="cuda")
    x, y, v, w = (r(T, C) * 9).to(dt), (r(T, C) * 3).half(), r(C) * 2, r(C)
    x[0, :2], y[0, :2] = 65000.0, 900.0                      # massive channels: the stored fp16 residual saturates
    want = G.rms16(x, w, 1e-6, b=G.rms16(y, v, 1e-5)[1])
    got = G.rms16(x, w, 1e-6, b=y, post=(v, 1e-5))
    assert got[0].dtype == dt and all(torch.equal(a, b) for a, b in zip(got, want))
