"""BatchMTPDraft over lanes whose KV appends, as one captured graph (spec/heads/paired_mtp.py), on CPU with GraphFn replaced by an eager stub: positions
as inputs, pad and chain rows left as scratch, depth + 1 rows a lane whatever the backlog, the committed length of every lane set on the host. Over random rounds of mixed pending lengths the captured
batch drafts what the eager batch and each lane alone draft, with the same confidences and the same committed KV rows."""
import gc
import random
import weakref

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.cuda import graph_decode  # noqa: E402
from kyojin_core.spec.heads import paired_mtp as gm  # noqa: E402
from tests.spec.test_graph_mtp_graph import V, EagerGraphFn, ToyLayer, drafter, hid  # noqa: E402


def _lanes_run(group, toks, pos, x, out):
    R = int(x.shape[0]) // len(group)
    return torch.cat([ex.run(x=x[i * R:(i + 1) * R], pos=pos[i * R:(i + 1) * R])[out] for i, ex in enumerate(group)])


class Layer(ToyLayer):
    """the toy layer without its k-pool, on the positions given (an int list in the eager batch)"""
    def __init__(self):
        super().__init__()
        del self.state["kp"]

    def run(self, x, pos, _fill=False):
        kv, out = self.state["kv"], []
        for i in range(int(x.shape[0])):
            p = int(pos[i])
            kv["k"][p] = x[i]
            out.append(torch.tanh(x[i] + kv["k"][:p + 1].mean(0)))
        kv["n"] = int(pos[-1]) + 1
        return {"hidden": torch.stack(out)}


def _lanes(n, depth):
    out = []
    for i in range(n):
        d = drafter(0, depth)
        d.__class__ = gm.ConfMtpDrafter
        d.ex = Layer()
        d._graph_ok = lambda: True
        d.head = out[0].head if out else d.head
        out.append(d)
    out[0].head.be.draft_run_lanes = _lanes_run
    return out


@pytest.mark.parametrize("n,depth", [(2, 3), (4, 3), (6, 1), (3, 5)])
def test_the_captured_batch_drafts_what_the_eager_batch_drafts(monkeypatch, n, depth):
    monkeypatch.setattr(graph_decode, "GraphFn", EagerGraphFn)
    arms = {"eager": _lanes(n, depth), "graph": _lanes(n, depth), "alone": _lanes(n, depth)}
    for d in arms["eager"]:
        d._batch_capturable = lambda: False
    rnd = random.Random(n * 10 + depth)
    seqs = [[rnd.randrange(V) for _ in range(4 + i)] for i in range(n)]
    for lanes in arms.values():
        for d, seq in zip(lanes, seqs):
            d.reset(seq)
            d.feed(torch.cat([hid(t, j) for j, t in enumerate(seq)]), 0)
            d.push(seq[-1:])
    seqs = [s + s[-1:] for s in seqs]
    for r in range(8):
        got = {name: gm.ConfMtpDrafter.batch_propose(arms[name], depth) for name in ("eager", "graph")}
        alone = [d.propose(depth) for d in arms["alone"]]                # propose takes the chain's rows back, as the batch does
        assert alone == got["graph"][0], (r, alone, got["graph"][0])
        assert got["eager"][0] == got["graph"][0], (r, got)
        for a, b in zip(got["eager"][1], got["graph"][1]):
            assert a == pytest.approx(b, abs=1e-6), r
        for d, e in zip(arms["graph"], arms["eager"]):
            kv, ref = d.ex.state["kv"], e.ex.state["kv"]
            assert kv["n"] == ref["n"] == d.mv and torch.allclose(kv["k"][:d.mv], ref["k"][:d.mv], atol=1e-5, rtol=0), r   # the graph's pass has more rows
        for i, seq in enumerate(seqs):                                  # the next round: 1..depth + 1 new pairs, a count of its own per lane
            em = [rnd.randrange(V) for _ in range(rnd.randint(1, depth + 1))]
            taps = torch.cat([hid(t, len(seq) - 1 + j) for j, t in enumerate([seq[-1]] + em[:-1])])
            for lanes in arms.values():
                lanes[i].feed(taps)
                lanes[i].push(em)
            seq += em
    assert all(d.stats["graph_calls"] == 8 for d in arms["graph"]) and all(d.stats["graph_calls"] == 0 for d in arms["eager"])
    kept = arms["graph"][0].head._batch_graphs
    assert len(kept) == 1 and all(e.who == [None] for e in kept.values())      # whatever backlog a round brought: depth + 1 rows a lane


def test_a_backlog_past_the_graphs_rows_stays_eager(monkeypatch):
    monkeypatch.setattr(graph_decode, "GraphFn", EagerGraphFn)
    lanes = _lanes(2, 2)
    bd = gm.BatchMTPDraft(lanes, depth=2)
    H = torch.cat([hid(1, j) for j in range(5)])
    assert bd._run_fixed([([1] * 5, H, 0), ([1], H[:1], 0)]) is None
    lanes[1]._graph_ok = lambda: False
    assert bd._run_fixed([([1], H[:1], 0), ([1], H[:1], 0)]) is None


def test_a_served_batch_takes_its_graphs_with_it(monkeypatch):
    """the engine frees a drafting set by dropping its batch (out of memory, a new set): no graph may stay behind on the head"""
    monkeypatch.setattr(graph_decode, "GraphFn", EagerGraphFn)
    lanes = _lanes(3, 2)
    for d in lanes:
        d.reset([1, 2])
        d.feed(torch.cat([hid(1, 0), hid(2, 1)]), 0)
        d.push([3])
    bd = gm.BatchMTPDraft(lanes, warmups=1)
    pend = [d.pending() for d in lanes]
    bd.run(pend)
    bd.run(pend[:2], [0, 1])                                        # a subset keeps its graphs with the others
    assert len(bd.graphs) == 2 and "_batch_graphs" not in lanes[0].head.__dict__
    held = [weakref.ref(e.gf) for e in bd.graphs.values()]
    del bd
    gc.collect()
    assert [w() for w in held] == [None, None]
