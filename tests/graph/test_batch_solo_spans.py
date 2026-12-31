"""run_batch over ONE session runs the stateful fused spans (as Executor.run does): the span fn gets that session's state and the run's positions
in be._cur_pos (restored after); several sessions keep the per-node path. Same logits on every path."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.graph.program import Program, Span  # noqa: E402

V, D = 7, 4


class Be:
    """toy maths under real CATALOG block names (the per-node path looks the block up): attn_mla = stateful running offset, sigmoid_gate = x2"""
    _cur_pos = "outside"

    def embed(self, tokens, **k):
        return torch.nn.functional.one_hot(tokens % D, D).float() * (tokens[:, None].float() + 1)

    def attn_mla(self, x, *, state, **k):                                     # stateful: adds the session's running offset, then advances it
        y = x + state["n"]
        state["n"] += x.shape[0]
        return y

    def sigmoid_gate(self, x, **k):
        return x * 2.0

    def lm_head(self, h, **k):
        return torch.stack([h.sum(-1) * (j + 1) for j in range(V)], -1)


def _ex(n0, calls):
    nodes = [NS(id="emb", block="embed", params={}, weights={}, ins=["tokens"], outs=["x"], state=None),
             NS(id="acc", block="attn_mla", params={}, weights={}, ins=["x"], outs=["a"], state="s"),
             NS(id="sc", block="sigmoid_gate", params={}, weights={}, ins=["a"], outs=["b"], state=None),
             NS(id="head", block="lm_head", params={"vocab": V, "softcap": 0.0}, weights={}, ins=["b"], outs=["logits"], state=None)]
    g = NS(nodes=nodes, outputs=("logits",))

    def fused(be, span, vals, weight, state):                          # the fused acc + scale: same maths, one call
        calls.append((id(state), be._cur_pos.clone() if torch.is_tensor(be._cur_pos) else be._cur_pos))
        x = vals["x"]
        y = (x + state["s"]["n"]) * 2.0
        state["s"]["n"] += x.shape[0]
        return {"b": y}
    prog = Program(g, [nodes[0], Span("acc_scale", nodes[1:3], ("b",), ("x",), fused), nodes[3]])
    return NS(g=g, be=Be(), w=lambda name: None, state={"s": {"n": n0}}, _prog=prog)


def _want(toks, n0s):
    be = Be()
    return torch.stack([be.lm_head((be.embed(toks[i:i + 1]) + n) * 2.0)[0] for i, n in enumerate(n0s)])


def test_one_session_runs_the_stateful_span_with_its_state_and_positions():
    calls = []
    ex = _ex(5, calls)
    toks, pos = torch.tensor([3]), torch.tensor([41])
    out = run_batch([ex], tokens=toks, pos=pos)["logits"]
    assert torch.equal(out.reshape(1, V), _want(toks, [5]))
    assert len(calls) == 1 and calls[0][0] == id(ex.state)                  # the fused fn ran, on THIS session's state
    assert torch.equal(calls[0][1], pos)                                    # with this run's positions
    assert ex.be._cur_pos == "outside"                                      # restored after the span
    assert ex.state["s"]["n"] == 6


def test_several_sessions_keep_the_per_node_path():
    calls = []
    ex = [_ex(5, calls), _ex(9, calls)]
    toks = torch.tensor([3, 2])
    out = run_batch(ex, tokens=toks, pos=torch.tensor([41, 17]))["logits"]
    assert calls == []                                                      # the fn sees ONE state: never used for two sessions
    assert torch.equal(out.reshape(2, V), _want(toks, [5, 9]))
    assert [e.state["s"]["n"] for e in ex] == [6, 10]


@pytest.mark.parametrize("folds", [True, False])
def test_several_sessions_run_a_span_that_takes_lanes_through_the_hook(folds):
    """fn.lanes: the span gets graph/exec.Lanes; the hook folds the node after it, or refuses and the nodes run one by one: the same logits and states"""
    from kyojin_core.graph.exec import run_nodes
    ex, seen = [_ex(5, []), _ex(9, [])], []

    def hook(x, *, states, rows, times=None):
        seen.append(times)
        if times is not None and not folds:
            return None
        y = x + torch.tensor([[float(s["n"])] for s in states])
        for s in states:
            s["n"] += rows
        return y if times is None else y * times

    def fn(be, span, vals, weight, state):
        y = state.call(span.nodes[0], [vals["x"]], {}, dict(times=2.0))
        return run_nodes(be, span, vals, weight, state) if y is None else {"b": y}
    fn.lanes, ex[0].be.attn_mla_batch, ex[0]._prog.steps[1].fn = True, hook, fn
    toks = torch.tensor([3, 2])
    out = run_batch(ex, tokens=toks, pos=torch.tensor([41, 17]))["logits"]
    assert torch.equal(out.reshape(2, V), _want(toks, [5, 9])) and [e.state["s"]["n"] for e in ex] == [6, 10]
    assert seen == ([2.0] if folds else [2.0, None]) and ex[0].be._cur_pos == "outside"
