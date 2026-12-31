"""rmsnorm(q), rmsnorm(k), rope(q), rope(k) as one launch: the span rule, and the kernel bit for bit against the four launches it replaces."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import pattern_plan, span_fns
from kyojin_core.graph.program import Span, compile_program
from kyojin_core.graph.spec import Graph, Node


def _graph(q_eps=1e-6, mode="neox"):
    rope = {"dims": 64, "base": 1e4, "head_dim": 64, "mode": mode}
    nodes = [Node("qn", "rmsnorm", ("q", ), ("qn", ), {"eps": q_eps}, {"weight": "wq"}, "", {}), Node("kn", "rmsnorm", ("k", ), ("kn", ), {"eps": 1e-6}, {"weight": "wk"}, "", {}),
             Node("qr", "rope_heads", ("qn", "pos"), ("qr", ), dict(rope), {}, "", {}), Node("kr", "rope_heads", ("kn", "pos"), ("kr", ), dict(rope), {}, "", {})]
    return Graph("t", {}, ("q", "k", "pos"), ("qr", "kr"), nodes, {})


class _Be:
    fused, takes = 0, True

    def qk_norm_rope(self, q, k, pos, *, weights, eps, weight_offset, dims, base, head_dim, norm16):
        self.fused += 1
        assert norm16 == (q.dtype == torch.float16)                 # a 16-bit stream hands the norms on in fp16
        assert weights == ["WQ", "WK"] and (eps, weight_offset, dims, base, head_dim) == (1e-6, 0.0, 64, 1e4, 64)
        return (q + 1, k + 1) if self.takes else None

    def rmsnorm(self, x, *, eps, weight):
        return x

    def rope_heads(self, x, pos, **kw):
        return x + 1


@pytest.mark.parametrize("kw,takes,fused", [({}, True, 1), ({}, False, 1), ({"q_eps": 1e-5}, True, 0), ({"mode": "norm"}, True, 0)])
@pytest.mark.parametrize("dt", (torch.float32, torch.float16))
def test_the_span_takes_one_launch_or_leaves_its_nodes_to_the_executor(kw, takes, fused, dt):
    prog = compile_program(_graph(**kw), [(n, b, span_fns.FNS[n]) for n, b in pattern_plan.PATTERNS if n == "qk_norm_rope"])
    (span, ), be = prog.steps, _Be()
    assert isinstance(span, Span)
    be.takes = takes
    vals = {"q": torch.zeros(1, 4, dtype=dt), "k": torch.ones(1, 4, dtype=dt), "pos": torch.zeros(1)}
    out = span.fn(be, span, vals, {"wq": "WQ", "wk": "WK"}.get, {})
    assert be.fused == fused and (out is not None) == bool(fused and takes)
    assert out is None or out["qr"].tolist() == [[1.0] * 4] and out["kr"].tolist() == [[2.0] * 4]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("rows", (1, 4, 8))
@pytest.mark.parametrize("dt", (torch.float32, torch.float16, torch.bfloat16))      # the load width sets the order of the norm's sum: every pair counts
@pytest.mark.parametrize("hd", (64, 128, 256))
@pytest.mark.parametrize("norm16", (False, True))
def test_the_launch_has_the_bits_of_the_four_it_replaces(rows, hd, dt, norm16):
    G = pytest.importorskip("kyojin_core.backends.cuda.glue_triton")
    g = torch.Generator("cuda").manual_seed(rows)
    r = lambda *s, d=torch.float32: torch.randn(*s, generator=g, device="cuda", dtype=d)
    q, k, wq, wk = r(rows, 32 * hd, d=dt) * 9, r(rows, 4 * hd, d=dt), r(hd), r(hd)
    pos = torch.arange(rows, device="cuda") * 37 + 1000
    got = G.qk_norm_rope(q, k, wq, wk, pos, 1e-6, 1e6, hd, norm16)
    for x, w, y in ((q, wq, got[0]), (k, wk, got[1])):
        n = G.head_rmsnorm(x, w, 1e-6)
        assert torch.equal(y, G.rope_neox_first(n.half().float() if norm16 else n, pos, hd, 1e6, hd))
