"""Executor: a graph without a row_select node runs the lm_head on the last row only (head_rows == "last"), on every backend."""
import types

import numpy as np

from kyojin_core.graph import Executor
from kyojin_core.graph.spec import Node


def _ex(nodes):
    class Be:
        name = "fake"
        seen = []

        def lm_head(self, x, *, vocab, softcap, weight):
            self.seen.append(x.shape)
            return x

    ex = Executor.__new__(Executor)
    ex.g = types.SimpleNamespace(nodes=nodes)
    ex.be, ex.w, ex.state, ex.patch, ex.capture, ex.hook, ex._node_aware = Be(), (lambda n: 1), {}, None, None, None, False
    return ex


HEAD = Node("head", "lm_head", ("h",), ("logits",), {"vocab": 4, "softcap": 0.0}, {"weight": "head.weight"})


def test_last_row_only_without_row_select():
    ex = _ex([HEAD])
    ex._run_node(HEAD, {"h": np.zeros((8, 3)), "head_rows": "last"})
    assert ex.be.seen == [(1, 3)]


def test_all_rows_kept_when_asked_or_row_select():
    ex = _ex([HEAD])
    ex._run_node(HEAD, {"h": np.zeros((8, 3)), "head_rows": "all"})
    sel = Node("sel", "row_select", ("h", "head_rows"), ("xr",))
    ex2 = _ex([sel, HEAD])
    ex2._run_node(HEAD, {"h": np.zeros((8, 3)), "head_rows": "last"})
    assert ex.be.seen == [(8, 3)] and ex2.be.seen == [(8, 3)]


def test_default_head_rows_all_without_row_select_last_with_it():
    """a caller that passes no head_rows (drafter / observe / verify heads) keeps every row on a graph without row_select; row_select graphs keep the serving default"""
    assert _ex([HEAD]).default_head_rows() == "all"
    sel = Node("sel", "row_select", ("h", "head_rows"), ("xr",))
    assert _ex([sel, HEAD]).default_head_rows() == "last"


def test_a_prompt_on_torch_computes_one_logits_row():
    """the whole executor on the torch reference: the served prefill call (head_rows "last") sends one row to the head, with the last row's logits"""
    import pytest
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.spec import Graph
    be, g = TorchRef("cpu"), torch.Generator().manual_seed(0)
    w = {"emb": torch.randn(11, 8, generator=g), "head.weight": torch.randn(4, 8, generator=g)}
    graph = Graph("toy", {"vocab_size": 4}, ("tokens", "pos"), ("logits",), [Node("embed", "embed", ("tokens",), ("h",), {"norm_eps": 0.0}, {"table": "emb"}), HEAD], {})
    seen, lm_head = [], be.lm_head
    be.lm_head = lambda x, **kw: seen.append(tuple(x.shape)) or lm_head(x, **kw)
    ex = Executor(graph, be, lambda n: w[n])
    run = lambda **kw: ex.run(tokens=torch.tensor([3, 1, 7, 2]), pos=torch.arange(4), **kw)["logits"]                 # noqa: E731
    every, last = run(), run(head_rows="last")
    assert seen == [(4, 8), (1, 8)] and torch.allclose(every[-1:], last)
