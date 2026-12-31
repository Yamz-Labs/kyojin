"""Memory plan of one batched pass (graph/batch.run_batch): the values alive at any node do not grow with the number of layers. A fused span that runs
node by node (several sessions with state, or a refused kernel) frees its inner values after their last reader, as the one-session path does
(graph/program.run_fallback): a mixed step of 5.8K rows on a 24 GB card held every inner output of every layer (+3 GiB) and ran out of memory."""
import weakref
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.graph.program import Program, Span  # noqa: E402

V, D = 7, 4


class Be:
    """toy maths under real CATALOG block names; `peak` = the most block inputs / outputs alive at one call"""

    def __init__(self):
        self.refs, self.peak = [], 0

    def _see(self, *ts):
        self.refs = [r for r in self.refs if r() is not None]
        have = {id(r()) for r in self.refs}
        self.refs += [weakref.ref(t) for t in ts if id(t) not in have]
        self.peak = max(self.peak, len(self.refs))
        return ts[-1]

    def embed(self, tokens, **k):
        return self._see(torch.nn.functional.one_hot(tokens % D, D).float() * (tokens[:, None].float() + 1))

    def attn_mla(self, x, *, state, **k):
        state["n"] += x.shape[0]
        return self._see(x, x + state["n"])

    def sigmoid_gate(self, x, **k):
        return self._see(x, x * 0.5)

    def lm_head(self, h, **k):
        return torch.stack([h.sum(-1) * (j + 1) for j in range(V)], -1)


def _node(i, block, ins, outs, state=None, **params):
    return NS(id=i, block=block, params=params, weights={}, ins=list(ins), outs=list(outs), state=state)


def _pass(layers: int, sessions: int, stateful: bool, fused: bool = True):
    nodes, steps = [_node("emb", "embed", ["tokens"], ["x0"])], []
    steps.append(nodes[0])
    for l in range(layers):
        first = _node(f"a{l}", "attn_mla" if stateful else "sigmoid_gate", [f"x{l}"], [f"p{l}"], f"s{l}" if stateful else None)
        ns = [first, _node(f"b{l}", "sigmoid_gate", [f"p{l}"], [f"q{l}"]), _node(f"c{l}", "sigmoid_gate", [f"q{l}"], [f"x{l + 1}"])]
        nodes += ns
        steps += [Span("layer", ns, (f"x{l + 1}",), (f"x{l}",), lambda *a: None)] if fused else ns       # a kernel that refuses: node by node
    nodes.append(_node("head", "lm_head", [f"x{layers}"], ["logits"], vocab=V, softcap=0.0))
    g, be = NS(nodes=nodes, outputs=("logits",)), Be()
    prog = Program(g, steps + [nodes[-1]])
    execs = [NS(g=g, be=be, w=lambda name: None, state={f"s{l}": {"n": i} for l in range(layers)}, _prog=prog) for i in range(sessions)]
    out = run_batch(execs, tokens=torch.arange(sessions), pos=torch.zeros(sessions, dtype=torch.long))["logits"]
    return be.peak, out


@pytest.mark.parametrize("sessions,stateful", [(1, False), (4, False), (4, True)])
def test_live_values_do_not_grow_with_depth(sessions, stateful):
    shallow, deep = _pass(2, sessions, stateful)[0], _pass(24, sessions, stateful)[0]
    assert deep == shallow, f"{deep} values alive at 24 layers, {shallow} at 2"


def test_a_span_run_node_by_node_holds_no_more_than_plain_nodes():
    (span, a), (plain, b) = _pass(12, 4, True), _pass(12, 4, True, fused=False)
    assert span <= plain + 1 and torch.equal(a, b)                 # + 1: the span's own input lives until the span ends
