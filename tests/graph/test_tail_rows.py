# SPDX-License-Identifier: MIT
"""What only feeds the head of a prompt pass runs on the rows the head reads (graph/tail_rows): same logits, fewer rows, and nothing cut that a state, a drafter or a
caller of every row still reads."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.spec import CATALOG, Graph, Node  # noqa: E402
from kyojin_core.graph.tail_rows import tail  # noqa: E402
from kyojin_core.spec.state_iface import head_last_row  # noqa: E402

D = 8


def _node(i, block, ins, outs, **kw):
    """a node with every parameter and weight the catalog wants of its block"""
    spec = CATALOG[block]
    return Node(i, block, ins, outs, {k: 0 for k in spec.params}, {k: k for k in spec.weights if not k.endswith("?")}, **kw)


class Be:
    """a two-layer row-wise model with a running sum as its state; notes how many rows every block ran on"""

    def __init__(self):
        self.rows = []

    def _seen(self, block, x):
        self.rows.append((block, len(x)))
        return x

    def embed(self, tokens, **k):
        return torch.nn.functional.one_hot(tokens % D, D).float()

    def attn_gqa(self, x, *, state, **k):
        y = self._seen("attn_gqa", x).cumsum(0) + state.get("s", 0.0)
        state["s"] = y[-1]
        return y

    def rmsnorm(self, x, **k):
        return self._seen("rmsnorm", x) * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)

    def dense_mlp(self, x, **k):
        return self._seen("dense_mlp", x) * 3 + x.roll(1, -1)

    def add(self, a, b, **k):
        return a + b

    def row_select(self, x, rows, **k):
        return x[-1:] if isinstance(rows, str) and rows == "last" else x

    def lm_head(self, h, **k):
        return self._seen("lm_head", h)[-1:] if in_last() else h


def in_last():
    from kyojin_core.spec.state_iface import in_head_last
    return in_head_last()


def _graph(taps=(), select=False):
    nodes, h = [_node("e", "embed", ("tokens",), ("h",))], "h"
    for i in range(2):
        nodes += [_node(f"a{i}", "attn_gqa", (h,), (f"a{i}.o",), state=f"s{i}"), _node(f"r{i}", "add", (h, f"a{i}.o"), (f"r{i}.o",)),
                  _node(f"n{i}", "rmsnorm", (f"r{i}.o",), (f"n{i}.o",)), _node(f"m{i}", "dense_mlp", (f"n{i}.o",), (f"m{i}.o",)),
                  _node(f"l{i}", "add", (f"r{i}.o", f"m{i}.o"), (f"l{i}.o",))]
        h = f"l{i}.o"
    if select:
        nodes, h = [*nodes, _node("sel", "row_select", (h, "head_rows"), ("sel.o",))], "sel.o"
    nodes.append(_node("head", "lm_head", (h,), ("logits",)))
    return Graph("t", {}, ("tokens", "pos", *(("head_rows",) if select else ())), ("logits", *taps), nodes, {f"s{i}": {"kind": "x"} for i in range(2)})


def _exec(**kw):
    g, be = _graph(**kw), Be()
    return Executor(g, be, lambda name: 0, lambda slot, spec: {}), be


def _mlp_rows(be):
    return [n for b, n in be.rows if b == "dense_mlp"]


def test_the_tail_starts_behind_the_last_state_and_the_last_tap():
    g = _graph()
    assert (g.nodes[tail(g.nodes, g.outputs)[0]].id, tail(g.nodes, g.outputs)[1]) == ("r1", ("l0.o", "a1.o"))
    late = _graph(taps=("l1.o",))
    assert tail(late.nodes, late.outputs) == (len(late.nodes), ())      # a head alone is cut by its own rule


@pytest.mark.parametrize("select", [False, True])
def test_a_prompt_read_alone(select):
    t, p = torch.arange(20) * 7, torch.arange(20)
    (a, be), (b, every) = _exec(select=select), _exec(select=select)
    with head_last_row():
        got = a.run(tokens=t, pos=p, head_rows="last")["logits"][-1]
    assert torch.equal(got, b.run(tokens=t, pos=p, head_rows="all")["logits"][-1])
    assert _mlp_rows(be) == [20, 1] and _mlp_rows(every) == [20, 20]
    assert torch.equal(a.state["s1"]["s"], b.state["s1"]["s"])


@pytest.mark.parametrize("case", ["tap", "capture", "few"])
def test_rows_somebody_reads_are_kept(case):
    ex, be = _exec(taps=("l1.o",) if case == "tap" else ())
    if case == "capture":
        ex.capture = {"l1.o"}
    n = 4 if case == "few" else 20
    with head_last_row():
        out = ex.run(tokens=torch.arange(n), pos=torch.arange(n), head_rows="last")
    assert _mlp_rows(be) == [n, n]
    assert case != "tap" or out["l1.o"].shape[0] == n


@pytest.mark.parametrize("keep_rows", [False, True])
@pytest.mark.parametrize("select", [False, True])
def test_a_read_beside_decode_rows(select, keep_rows):
    seg, head = [1, 1, 18], [0, 1, 19]
    t, p = torch.arange(20) * 5, torch.arange(20)
    logits, rows = [], []
    for reads in (True, False):
        g, be = _graph(select=select), Be()
        ex = [Executor(g, be, lambda name: 0, lambda slot, spec: {}) for _ in seg]
        logits.append(run_batch(ex, seg_lens=seg, head_idx=head, keep_rows=keep_rows, tokens=t, pos=p, **({"reads": True} if reads else {}))["logits"])
        rows.append(_mlp_rows(be))
    assert rows == [[20, 3], [20, 20]] and logits[0].shape == (3, D) and torch.equal(*logits)


def test_no_cut_while_routed_experts_run_on_a_second_queue(seg=(1, 1, 18), head=(0, 1, 19)):
    """graph/side_queue: the last layer's experts are the tail's first steps, the shared expert runs beside them. A cut there is a gather on one queue whose result
    the other reads before the join"""
    g = _graph()
    at = next(i for i, n in enumerate(g.nodes) if n.id == "m1")
    routed = [_node("ro", "moe_route", ("n1.o",), ("ro.o",)), _node("ex", "moe_experts", ("n1.o", "ro.o"), ("ex.o",)), g.nodes[at], _node("su", "add", ("ex.o", "m1.o"), ("su.o",)),
              _node("l1", "add", ("r1.o", "su.o"), ("l1.o",))]
    g = Graph("t", {}, g.inputs, g.outputs, [*g.nodes[:at], *routed, *g.nodes[at + 2:]], g.states)
    logits, rows, queues = [], [], []

    class Queue:
        enter, leave, join = (lambda self, w=w: queues.append(w) for w in ("enter", "leave", "join"))

    class Routed(Be):
        two = False
        side_ok = staticmethod(lambda w: lambda step: True)

        def side_queue(self):
            return Queue() if self.two else None

        def moe_route(self, x, **k):
            return x

        def moe_experts(self, x, r, **k):
            return self._seen("moe_experts", x) * 2 + r
    for two, reads in ((True, True), (False, True), (False, False)):
        be = Routed()
        be.two = two
        ex = [Executor(g, be, lambda name: 0, lambda slot, spec: {}) for _ in seg]
        logits.append(run_batch(ex, seg_lens=list(seg), head_idx=list(head), tokens=torch.arange(20) * 5, pos=torch.arange(20), **({"reads": True} if reads else {}))["logits"])
        rows.append([n for b, n in be.rows if b == "moe_experts"])
    assert queues == ["enter", "leave", "join"] and rows == [[20], [3], [20]]
    assert all(torch.equal(x, logits[2]) for x in logits)


@pytest.mark.parametrize("tap", ["l0.o", "a1.o", "r1.o", "n1.o"])
def test_a_tap_the_tail_reads_too_is_handed_out_whole(tap):
    """a drafter's tap may be what the last layer reads, or a value inside it: the tail runs on the head's rows, the drafter gets every row"""
    t, p, seg = torch.arange(20) * 5, torch.arange(20), [1, 1, 18]
    got, mlp = [], []
    for last in (True, False):
        ex, be = _exec(taps=(tap,))
        if last:
            with head_last_row():
                got.append(ex.run(tokens=t, pos=p, head_rows="last")[tap])
        else:
            got.append(ex.run(tokens=t, pos=p, head_rows="all")[tap])
        mlp.append(_mlp_rows(be))
    assert mlp == [[20, 1], [20, 20]] and got[1].shape == (20, D) and torch.equal(*got)
    got, mlp = [], []
    for reads in (True, False):
        g, be = _graph(taps=(tap,)), Be()
        ex = [Executor(g, be, lambda name: 0, lambda slot, spec: {}) for _ in seg]
        got.append(run_batch(ex, seg_lens=seg, head_idx=[0, 1, 19], keep_rows=True, tokens=t, pos=p, **({"reads": True} if reads else {}))[tap])
        mlp.append(_mlp_rows(be))
    assert mlp == [[20, 3], [20, 20]] and got[1].shape == (20, D) and torch.equal(*got)
