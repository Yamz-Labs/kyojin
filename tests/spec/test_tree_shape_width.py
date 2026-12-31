# SPDX-License-Identifier: MIT
"""a draft tree from the drafter's own probabilities: its shape (spec/tree.Lattice), its width (SpecController.tree_rows) and the move of its accepted rows"""
import itertools

import numpy as np
import pytest

from kyojin_core.spec import state_iface as SI, tree as T
from kyojin_core.spec.policy import SpecController


def _lattice(depth=3, k=4, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(k) * .5, size=(depth, k))
    p[0] = p[0][:1]                                                 # position 0 follows the anchor: one row, repeated
    return T.Lattice([[10 * d + i for i in range(k)] for d in range(depth)], p)


@pytest.mark.parametrize("seed", range(5))
def test_rows_are_the_best_paths(seed):
    """the first n rows = the n most probable paths of the whole table, conditional probabilities included; any prefix of them is a tree"""
    lat, t = _lattice(seed=seed), T.DraftTree(1)
    gain = np.exp(t.grow(lat, 20))
    every = []
    for d in range(1, 4):
        for path in itertools.product(range(4), repeat=d):
            a, p = 0, 1.0
            for i, x in enumerate(path):
                p, a = p * lat.p[i][a][x], x
            every.append(p)
    assert np.allclose(gain, sorted(every, reverse=True)[:20]) and all(t.parent[r] < r for r in range(1, len(t)))
    toks, ps = lat.chain()
    assert np.allclose(lat.along(toks), ps) and T.Lattice.of(lat) is lat


def _controller(ms, kept=None):
    c = object.__new__(SpecController)
    from kyojin_core.spec.policy import Rate
    c.mode, c._assist_n, c.conf = "head", None, True
    c.kept = Rate(1.0, 4.0, 0.95), Rate(kept or 1.0, 4.0, 0.95)
    c.cost = type("Cost", (), {"verify": staticmethod(ms)})()
    c._R = lambda: 0.05                                            # tokens per ms the request gets
    return c


def test_width_follows_the_price_of_rows():
    gain, own = [.6 * .93 ** i for i in range(31)], [.6 * .7 ** i for i in range(4)]
    flat, steep = _controller(lambda r: 30.0), _controller(lambda r: 20.0 * r)
    assert flat.tree_rows(gain, 32, own) == 32 and flat.tree_rows(gain, 16, own) == 16
    assert steep.tree_rows(gain, 32, own) == 0                      # rows that cost more than they bring: the chain
    step = _controller(lambda r: 30.0 if r <= 16 else 90.0)
    assert step.tree_rows(gain, 32, own) == 16
    assert _controller(lambda r: 30.0 + r, kept=.2).tree_rows(gain, 32, own) == 0      # trees that keep a fifth of what they promise


def test_a_tree_round_measures_the_chains_promise():
    """a head whose confidences promise deep chains the text leaves after one token: rounds that read trees teach it, so the chain is not believed again"""
    c = SpecController(head_depth=8, conf=True)
    c.cost.seed({r: .03 + .0002 * r for r in range(1, 17)})
    own = [.95 ** (i + 1) for i in range(8)]
    for _ in range(30):
        c.mode, c.cur, c._assist_n, c.ps = "head", list(range(8)), None, []
        assert c.tree_rows([.99] * 15, 16, own) == 16
        c.push([0, 99])                                             # the text: the chain's first token, then another one
        c.observe(12, 2, 33.0, 8, rows=16)
    c.mode, c._assist_n = "head", None
    assert c.tree_rows([.4] * 15, 16, own) == 16                    # 6 rows' worth against a chain that promises 6.7 and holds 1


@pytest.mark.parametrize("ring", [0, 40])
def test_accepted_rows_move_to_the_front(ring):
    torch = pytest.importorskip("torch")
    n0, rows, path, cap = 35, 8, [0, 1, 4, 7], 40 if ring else 64
    sts, want = {}, {}
    for i in range(3):
        kk, vv = torch.randn(2, cap, 4), torch.randn(2, cap, 4)
        sts[i] = {"kk": kk, "vv": vv, "n": n0 + rows, **({"_ring": ring, "_ring_win": 8} if ring else {})}
        w = kk.clone(), vv.clone()
        for a, b in zip(w, (kk.clone(), vv.clone())):
            for j, r in enumerate(path):
                a[:, (n0 + j) % cap] = b[:, (n0 + r) % cap]
        want[i] = w
    at = [st["kk"].data_ptr() for st in sts.values()]
    assert SI.pick_rows(sts, n0, path, rows)
    assert all(torch.equal(sts[i]["kk"], want[i][0]) and torch.equal(sts[i]["vv"], want[i][1]) for i in sts)
    assert at == [st["kk"].data_ptr() for st in sts.values()]       # in place: captured passes address these buffers
