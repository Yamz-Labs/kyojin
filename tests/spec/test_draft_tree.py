# SPDX-License-Identifier: MIT
"""spec/tree.py: the common draft tree, and temperature 0 through it = the plain text, token for token, on toy packs (both frameworks' row paths)."""
import contextlib
import io
import random

import numpy as np
import pytest

from kyojin_core.engine.lone import turn
from kyojin_core.spec import tree as T
from kyojin_core.spec.copy_index import CopyIndex
from kyojin_core.spec.drafters import Drafter
from kyojin_core.spec.round import SpecState
from tests.formats import packs
from tests.formats.serve import IDS

NEW = 40


# ---- the tree itself
def test_build_keeps_the_chain_first_and_walks_the_best_path():
    t = T.build(9, [1, 2, 3], [[(1, .6), (5, .3)], [(2, .5), (6, .4)], [(3, .9), (7, .05)]], [([5, 8, 8], [.4, .8, .8])], 12)
    assert list(t)[:4] == [9, 1, 2, 3] and t.parent[:4] == [-1, 0, 1, 2]                  # an accepted chain needs no KV move
    assert all(p < r for r, p in enumerate(t.parent)) and len(t) <= 12
    assert t.drafted == len(t) - 1 and t.levels == 3
    at = {tuple(_text(t, r)): r for r in range(len(t))}
    assert len(at) == len(t)                                                              # a trie: no text twice
    target = [0] * len(t)
    target[0], target[at[9, 5]], target[at[9, 5, 8]] = 5, 8, 4
    assert t.walk(target) == [0, at[9, 5], at[9, 5, 8]]
    anc = t.ancestors()
    assert np.array_equal(np.flatnonzero(anc[at[9, 5, 8]]), t.walk(target)) and np.array_equal(anc.sum(1) - 1, t.depth)


def _text(t, r):
    out = []
    while r >= 0:
        out.append(t[r])
        r = t.parent[r]
    return out[::-1]


def test_pads_are_never_walked_and_rows_are_bounded():
    t = T.build(7, [7], rows=4).pad(6)
    assert len(t) == 6 and t.drafted == 1 and t.levels == 1
    assert t.walk([7, 7, 7, 7, 7, 7]) == [0, 1]
    wide = [[(i * 10 + j, .1) for j in range(9)] for i in range(9)]
    assert len(T.build(1, [0, 10], wide, rows=99)) == T.MAX_ROWS
    assert list(T.build(1, list(range(40)), rows=16)) == [1, *range(15)]


def test_ancestor_words_hold_32_rows():
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.tree_rows import TreeRows
    t, pos = T.build(1, range(2, 33), rows=32), torch.arange(5, 37)
    words = TreeRows(pos, *TreeRows.inputs(t, pos)).words().tolist()
    assert [[w >> j & 1 for j in range(32)] for w in words] == t.ancestors().astype(int).tolist()


def test_widen_without_alternatives_is_the_chain():
    assert T.widen((object(),), 1, [2, 3], 16) == [2, 3]
    assert T.widen((), 1, [], 16) == []


def test_copy_index_branches_are_the_distinct_continuations():
    ix = CopyIndex((3, 2), min_match=1)
    ix.reset([1, 2, 3, 4, 5, 9, 1, 2, 3, 6, 7, 9, 1, 2, 3])
    got = ix.branches(2)
    assert sorted(s for s, _ in got) == [[4, 5], [6, 7]] and abs(sum(p[0] for _, p in got) - 1) < 1e-9


# ---- served text
class _Rounds:
    """a policy of fixed depth over a drafter that knows the text and is often wrong: the true token sits at a random rank of every position"""
    def __init__(self, truth, rng, depth):
        self.truth, self.rng, self.depth, self.at = truth, rng, depth, 0

    def round(self, dr, left, **kw):
        self.lv = []
        for i in range(min(self.depth, left)):
            toks = self.rng.sample(range(packs.V), 3)
            if self.at + i < len(self.truth):
                toks[self.rng.choice((0, 0, 1, 2))] = self.truth[self.at + i]
            self.lv.append([(t, p) for t, p in zip(dict.fromkeys(toks), (.5, .3, .1))])
        return [lev[0][0] for lev in self.lv]

    def tree_sources(self, depth):
        return self.lv, []

    def push(self, toks):
        self.at += len(toks)

    def update(self, *a):
        pass


def _decode(verifier, truth, depth, seed):
    rounds = _Rounds(truth, random.Random(seed), depth)
    out, sst, wide, moved = [], SpecState(Drafter(), rounds), 0, 0
    tok = truth[0]
    rounds.at = 1
    while len(out) < NEW - 1:
        ver = verifier(tok, len(IDS) + len(out))
        _, r = turn(rounds, None, sst, lambda d: ver, tok, 8, room=99)
        wide += any(isinstance(row, T.DraftTree) for row in ver.rows)
        moved += r.accepted > 0 and r.emitted[:r.accepted] != [t for t, *_ in (lev[0] for lev in rounds.lv)][:r.accepted]
        out += r.emitted
        tok = out[-1]
    return [truth[0]] + out[:NEW - 1], wide, moved


@pytest.fixture(params=["gqa", "sliding", "moe"])
def pack(request, tmp_path):
    return packs.write(str(tmp_path), request.param, next(iter(packs.ST_FORMATS)))[1]


_LAST = []                                                             # the decoders the loads built


def _torch(path, device="cpu", graph=False):
    pytest.importorskip("torch")
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.spec.graph_spec import PlainDecode
    with contextlib.redirect_stderr(io.StringIO()):
        pk = load_pack(path, device)
    dec = PlainDecode(Executor(pk.graph, pk.backend, pk.weights, pk.new_state), graph=graph)
    dec.verify_width = lambda n, most=None: n
    lg = dec._prompt_rows(IDS, 0)["logits"]
    if graph:
        dec._decode_graph(len(IDS) + NEW + T.MAX_ROWS)
    _LAST.append(dec)
    return int(lg[-1].argmax()), lambda tok, p: dec.plain_step(tok, p, None), lambda tok, p: dec.solo_verifier(p)


def _torch_gpu(path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / HIP device")
    return _torch(path, "cuda", True)


def _mlx(path):
    pytest.importorskip("mlx.core")
    from kyojin_core.server.mlx_engine import MlxEngine
    from kyojin_core.server.mlx_meta import load_meta
    with contextlib.redirect_stderr(io.StringIO()):
        eng = MlxEngine.from_pack(load_meta(path), ctx=256, slots=1, log=lambda *a: None)
        eng.st = st = eng.make_stepper()
    eng.fed = []
    _LAST.append(eng)
    first = int(np.argmax(np.array(st.prefill(IDS))[-1]))
    return first, lambda tok, p: st.step_argmax([tok]), lambda tok, p: eng._verifier()


@pytest.mark.parametrize("load", [_torch, _torch_gpu, _mlx])
@pytest.mark.parametrize("rows", [16, 32])
def test_greedy_text_is_the_plain_text(pack, load, rows, monkeypatch):
    first, step, _ = load(pack)
    plain = [first]
    while len(plain) < NEW:
        plain.append(int(step(plain[-1], len(IDS) + len(plain) - 1)))
    monkeypatch.setenv("KYOJIN_SPEC_TREE", str(rows))
    first, _, verifier = load(pack)
    got, wide, moved = _decode(verifier, plain, 5, rows)
    assert got == plain
    if load is _torch_gpu and getattr(_LAST[-1].ex.be, "capture_safe_multi", lambda: True)():                                             # the tree pass is a captured graph, not an eager run
        assert max(g.n_replay for k, g in _LAST[-1]._g.items() if k != 1) >= 4
    assert wide >= 4 and moved >= 3                                    # trees were verified, and paths beside the drafted chain were kept


@pytest.mark.parametrize("rows", [8, 12, 16, 32])
def test_the_warm_up_tree_has_the_rows_of_its_width(rows):
    t = T.sample(list(range(100, 100 + rows)))
    assert len(t) == rows and not t.linear and t.ancestors().shape[0] == rows
    assert T.sample(list(range(rows))[:1] * rows).levels >= 1          # equal tokens merge, the pads fill the width


@pytest.mark.parametrize("load", [_torch, _torch_gpu])
def test_warm_up_passes_every_tree_width(pack, load, monkeypatch):
    """no tree width is captured inside a request: the warm-up ran each one, kept one row, and the text after it is the plain text"""
    from kyojin_core.spec.graph_spec import GraphSpec
    monkeypatch.setenv("KYOJIN_SPEC_TREE", "16")
    first, step, _ = load(pack)
    dec, seen = _LAST[-1], []
    dec.n, dec._timed_text, dec.vdepth, dec.conf, dec.dr = len(IDS), list(IDS), 15, True, type("D", (), {"tree_sources": None})()
    run = dec._pass
    monkeypatch.setattr(dec, "_pass", lambda toks, p0, argmax=True: seen.append((len(toks), isinstance(toks, T.DraftTree))) or run(toks, p0, argmax))
    dec._time_spec_widths = lambda *a, **k: GraphSpec._time_spec_widths(dec, *a, **k)
    GraphSpec._warm_trees(dec)
    assert {w for w, tree in seen if tree} == {8, 12, 16} and all(tree for _, tree in seen)
    if dec.graph and getattr(dec.ex.be, "capture_safe_multi", lambda: True)():
        assert all(dec._g[k].n_capture == 1 for k in dec._g if isinstance(k, tuple))
    seen.clear()
    dec.dr = object()                                                  # a drafter without alternatives: nothing to build
    GraphSpec._warm_trees(dec)
    assert not seen


def test_a_running_tree_is_the_rounds_answer():
    """a pass launched before its draft was read: read() gives back the device's rows, widen answers with that tree and tells the policy its width"""
    from types import SimpleNamespace
    import numpy as np
    lat = T.Lattice([[5, 6], [7, 8], [9, 10]], np.array([[[.7, .3]], [[.6, .4]], [[.9, .1]]]))
    t = T.DraftTree(1)
    t.grow(lat, 5)
    t = t.cut(6).pad(8)
    rows = [*T.shape(t).tolist(), list(t)]
    dev = T.read(rows, [0.0 if s == float("-inf") else float(np.exp(s)) for s in t.score])
    assert list(dev) == list(t) and dev.parent == t.parent and dev.depth == t.depth and T.shape(dev).tolist() == T.shape(t).tolist()
    src, heard = SimpleNamespace(tree_sources=lambda depth: (lat, [])), []
    assert T.widen((src,), 1, [5, 7, 9], 8, choose=lambda g, m, o, ran=0: heard.append(ran) or 0, ran=dev) is dev and heard == [8]
    heard.clear()
    pick = lambda g, m, o, ran=0: heard.append(ran) or 3
    t = T.widen((src,), 1, [5, 7, 9], 8, choose=pick, width=lambda n, most=None: 6 if most else n)
    assert len(t) == 6 and t.drafted == 5 and heard == [0, 6]          # no 3-row pass yet: the 6-row one is filled, and the policy hears it
    assert T.widen((src,), 1, [5, 7, 9], 8, choose=pick, width=lambda n, most=None: n) == [5, 7]
    assert len(T.widen((src,), 1, [5, 7, 9], 8, choose=pick, width=lambda n, most=None: n if most else 8)) == 3      # one text without a chain pass: read as a tree
    assert T.widen((src,), 1, [6, 7], 8, choose=lambda g, m, o, ran=0: 8, ran=dev) == [6, 7]          # the round copies another text: the launched pass is not its answer
