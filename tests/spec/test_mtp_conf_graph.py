"""ConfMtpDrafter as captured stages (spec/heads/paired_mtp.py) on CPU, GraphFn replaced by an eager stub: one graph per fill with its first draft, one of
one more step, and the fill queued behind a verify pass nobody has read. Over random rounds: the drafts, the confidences and the layer's KV of the eager chain."""
import random

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.cuda import graph_decode  # noqa: E402
from kyojin_core.spec import tree  # noqa: E402
from kyojin_core.spec.heads import paired_mtp as gm  # noqa: E402
from tests.spec.test_graph_mtp_graph import V, EagerGraphFn, ToyLayer, drafter, hid  # noqa: E402


def conf_drafter(seed, graph):
    d = drafter(seed)
    d.__class__ = gm.ConfMtpDrafter
    d.ext = 4                                                        # what the policy asks past the head's own depth
    d.ex = ToyLayer()
    del d.ex.state["kp"]                                             # a KV layer
    kv = d.ex.state["kv"]

    def run(x, pos, _fill=False):
        out = []
        for i in range(int(x.shape[0])):
            p = int(pos[i])
            kv["k"][p] = x[i]
            out.append(torch.tanh(x[i] + kv["k"][:p + 1].mean(0)))
        kv["n"] = int(pos[-1]) + 1
        return {"hidden": torch.stack(out)}
    d.ex.run = run
    d._graph_ok = lambda: graph
    return d


@pytest.mark.parametrize("behind", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_captured_stages_draft_what_the_eager_chain_drafts(monkeypatch, seed, behind):
    monkeypatch.setattr(graph_decode, "GraphFn", EagerGraphFn)
    monkeypatch.setattr(gm, "graph_states_ok", lambda st: True)
    eager, graph = conf_drafter(seed, False), conf_drafter(seed, True)
    arms, rnd, used = (eager, graph), random.Random(seed), 0
    seq = [rnd.randrange(V) for _ in range(6)]
    for d in arms:
        d.reset(seq)
        d.feed(torch.cat([hid(t, j) for j, t in enumerate(seq)]), 0)
    seq.append(rnd.randrange(V))
    for d in arms:
        d.push(seq[-1:])
    for i in range(16):
        n1, n2 = rnd.randint(1, 2), rnd.randint(0, 2)
        got = []
        used += graph._behind is not None
        for d in arms:
            a, b = d.propose_conf(n1), d.extend_conf(n2)
            got.append((a[0] + b[0], a[1] + b[1]))
        assert got[0][0] == got[1][0] and len(got[0][0]) == n1 + n2, (i, got)
        assert got[0][1] == pytest.approx(got[1][1], abs=1e-6), i
        drafts, p0 = got[0][0], len(seq) - 1
        keep = rnd.randint(0, len(drafts))                            # drafts the target takes, then its own token
        target = drafts[:keep] + [(drafts[keep] + 1) % V if keep < len(drafts) else rnd.randrange(V)]
        target += [rnd.randrange(V) for _ in range(len(drafts) - keep)]
        taps = torch.cat([hid(t, p0 + j) for j, t in enumerate([seq[-1]] + drafts)])
        assert graph.head._ran is graph and eager.head._ran is None
        if behind:
            graph.head.draft_behind(tree.shape([seq[-1]] + drafts), torch.tensor(target), taps, p0)
        for d in arms:
            d.feed(taps[:keep + 1], p0)
            d.push(target[:keep + 1])
        seq += target[:keep + 1]
        n = [d.ex.state["kv"]["n"] for d in arms]
        assert n[0] == n[1] == graph.mv, (i, n)
        gap = (eager.ex.state["kv"]["k"][:n[0]] - graph.ex.state["kv"]["k"][:n[0]]).abs().max().item()
        print("gap", i, gap)
        assert gap <= (2e-6 if behind else 0.0), i                    # behind: the fill takes T rows in one product, the eager one R
    assert graph.stats["graph_calls"] > 0 and eager.stats["graph_calls"] == 0 and used == (15 if behind else 0)


def test_a_pooled_index_stays_eager():
    d = drafter(0)
    d.__class__ = gm.ConfMtpDrafter
    d._graph_ok = lambda: True
    assert gm.graph_states_ok(d.ex.state) and not d._can_graph_rows(1)


def test_a_layer_with_one_index_key_per_row_is_captured():
    assert gm.graph_states_ok({"a": {"kk": 1, "vv": 1, "n": 0}, "i": {"ikbuf": 1, "ikbuf16": 1, "n": 0}})


@pytest.mark.parametrize("graph", [False, True])
def test_the_warm_up_starts_the_layer_at_row_0_and_leaves_it_empty(monkeypatch, graph):
    monkeypatch.setattr(gm, "graph_states_ok", lambda st: True)
    monkeypatch.setattr(graph_decode, "GraphFn", type("Fn", (EagerGraphFn,), {"settled": lambda self: self.runs > 1}))
    d, seen = conf_drafter(0, graph), []
    run = d.ex.run
    d.ex.run = lambda x, pos, **k: (seen.append(int(pos[0])), run(x, pos, **k))[1]
    cost = d.warmup(16)
    assert seen[0] == 0 and 16 in seen and list(cost) == (list(range(1, 9)) if graph else [1])
    assert not d.pend and not d.ids and d.mv == 0 and d._ext is None and d._behind is None


def test_a_lane_of_a_served_batch_hands_its_pairs_to_the_batched_draft():
    d = conf_drafter(0, False)
    assert d.slot_head and d.KV_APPENDS
    d.TOKEN_SHIFT = 1                                                 # pairs (tok_{j+1}, h_j), as a registered layer graph
    seq = [1, 2, 3, 4]
    d.reset(seq)
    d.feed(torch.cat([hid(t, j) for j, t in enumerate(seq)]), 0)
    assert d.pending() is None and d.mv == 3                          # the last row's token is still to come
    d.push([5])
    toks, rows, p0 = d.pending()
    assert toks == [5] and int(rows.shape[0]) == 1 and p0 == 3 and d.mv == 4 and not d.pend


@pytest.mark.parametrize("cls, bound", [(gm.ConfMtpDrafter, True), (gm.MtpDrafter, True), (gm.Drafter, False)])
def test_the_batch_binds_an_mtp_layer_only_with_the_slot_contract(monkeypatch, cls, bound):
    from functools import partial
    from types import SimpleNamespace

    from kyojin_core.spec import binder
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    head = SimpleNamespace(drafter_cls=partial(cls, depth=1), new=lambda: None, taps=("hidden",), what="MTP layer graph toy")
    monkeypatch.setattr(binder, "find_head", lambda *a, **k: (head, "mtp"))
    pack = SimpleNamespace(graph=SimpleNamespace(config={}), backend=None, weights=None, path=None, tok_dir=None)
    monkeypatch.delenv("KYOJIN_SPEC_BATCH_MTP", raising=False)
    assert binder.bind_batch_mtp(pack, log=lambda m: None) == ((head.new, ["hidden"]) if bound else None)
    monkeypatch.setenv("KYOJIN_SPEC_BATCH_MTP", "0")
    assert binder.bind_batch_mtp(pack, log=lambda m: None) is None            # opt-out via KYOJIN_SPEC_BATCH_MTP=0
