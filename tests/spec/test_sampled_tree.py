# SPDX-License-Identifier: MIT
"""A draft tree under sampling: one plain draw per row, then the child that equals the draw. The emitted text has the exact law of plain sampling whatever
the tree holds (chi-square on whole sequences, with a wrong rule the test must refuse), and only free samplers read a tree. CPU only."""
import itertools
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402
from kyojin_core.spec import tree as T  # noqa: E402
from kyojin_core.spec.adapt import PolicyDepth  # noqa: E402
from kyojin_core.spec.policy import DraftPolicy  # noqa: E402
from tests.spec import test_draft_tree as DT  # noqa: E402
from tests.spec.test_rejection_sampling import check_dist  # noqa: E402

V, LEN, N = 6, 3, 6000
MUSE = Sampling(temperature=1.0, top_p=0.95, top_k=4)


def _target():
    """logits of a toy whose next token depends on the last two"""
    return 1.5 * torch.randn(V, V, V, generator=torch.Generator().manual_seed(3))


def _text(t, r):
    out = []
    while r >= 0:
        out.append(t[r])
        r = t.parent[r]
    return out[::-1]


def _tree(tok):
    """a drafter that is right about some tokens and wrong about others: three candidates a position, not in the target's order"""
    lat = [[((tok + d + k) % V, p) for k, p in enumerate((.5, .3, .1))] for d in range(3)]
    return T.build(tok, [lev[0][0] for lev in lat], lat, rows=8).pad(8)


def _law(table, sp):
    P = S.target_probs(table.reshape(-1, V), sp).double().reshape(V, V, V)
    P = P / P.sum(-1, keepdim=True)
    out = []
    for seq in itertools.product(range(V), repeat=LEN):
        a, b, p = 0, 1, 1.0
        for x in seq:
            p, a, b = p * float(P[a, b, x]), b, x
        out.append(p)
    return torch.tensor(out)


def _counts(table, sp, rule):
    counts, taken = torch.zeros(V ** LEN), 0
    rows = S.SampledRows([S.make_pick(sp)])
    for _ in range(N):
        hist, start = [0, 1], 2
        while len(hist) < start + LEN:
            t = _tree(hist[-1])
            ctx = [hist[:-1] + _text(t, r) for r in range(len(t))]
            am = rule(t, rows.tokens(NS(logits=[torch.stack([table[c[-2], c[-1]] for c in ctx])]), [t], 0))
            path = t.walk(am)
            rows.took(0, len(path))
            taken += len(path) > 1
            hist += [t[r] for r in path[1:]] + [am[path[-1]]]
        i = 0
        for x in hist[start:start + LEN]:
            i = i * V + x
        counts[i] += 1
    return counts, taken


def _keep(t, am):
    return am


def _greedy_child(t, am):
    """a wrong rule: any draw that some child holds takes the likeliest child"""
    first = {}
    for r in range(1, len(t)):
        if t.score[r] > float("-inf"):
            first.setdefault(t.parent[r], t[r])
    held = {(t.parent[r], t[r]) for r in range(1, len(t)) if t.score[r] > float("-inf")}
    return [first[r] if (r, x) in held else x for r, x in enumerate(am)]


@pytest.mark.parametrize("sp", [MUSE, Sampling(temperature=0.7)])
def test_the_walk_keeps_the_law_of_plain_sampling(sp):
    torch.manual_seed(0)
    table = _target()
    counts, taken = _counts(table, sp, _keep)
    assert taken > N // 4                                              # drafts were kept, not only drawn
    check_dist(counts, _law(table, sp), "tree")


def test_a_wrong_rule_is_seen():
    table = _target()
    counts, _ = _counts(table, MUSE, _greedy_child)
    with pytest.raises(AssertionError):
        check_dist(counts, _law(table, MUSE), "wrong")


def test_host_rows_draw_every_row_from_its_own_law():
    t = _tree(1)
    best = [3, 0, 5, 2, 1, 4, 0, 3]
    lg = torch.full((len(t), V), -9.0)
    lg[range(len(t)), best] = 9.0
    pk = S.make_pick(Sampling(temperature=1.0, top_k=1))
    for x in (lg, lg.numpy()):
        assert S.SampledRows([pk]).tokens(NS(logits=[x]), [t], 0) == best


def test_who_reads_a_tree():
    assert S.draws_tree(None) and S.draws_tree(S.make_pick(MUSE))
    assert S.draws_tree(S.make_pick(Sampling(temperature=1.0, seed=7)))   # its text does not depend on the tree
    assert not S.draws_tree(S.make_pick(Sampling(temperature=1.0, presence_penalty=.5)))
    assert not S.draws_tree(NS(sp=MUSE, verify=lambda lg, d: d))          # a grammar's pick


def test_a_fixed_depth_trades_its_whole_block_for_a_tree_of_the_same_rows():
    p = DraftPolicy(PolicyDepth(15))
    assert p.tree_rows([.5] * 15, 16, [.4] * 15) == 16 and p.next_rows == 16      # what the pass queued behind the next draft takes
    assert p.tree_rows([.5] * 15, 16, [.4] * 9) == 0                      # the end of the request cut the block
    assert DraftPolicy(PolicyDepth(4)).tree_rows([.5] * 15, 16, [.4] * 4) == 0      # 5 rows: no such tree pass


@pytest.mark.parametrize("kind", ["gqa", "sliding"])
def test_a_sampled_round_verifies_trees_on_a_served_pack(kind, tmp_path):
    """top_k 1: the law is one token, so the sampled text through trees is the plain greedy text"""
    path = DT.packs.write(str(tmp_path), kind, next(iter(DT.packs.ST_FORMATS)))[1]
    first, step, _ = DT._torch(path)
    plain = [first]
    while len(plain) < DT.NEW:
        plain.append(int(step(plain[-1], len(DT.IDS) + len(plain) - 1)))
    DT._torch(path)
    dec, pk = DT._LAST[-1], S.make_pick(Sampling(temperature=1.0, top_k=1))
    got, wide, moved = DT._decode(lambda tok, p: dec.solo_verifier(p, pk), plain, 5, 16)
    assert got == plain and wide >= 4 and moved >= 3


# ---- the lone run of a stepper engine (the Mac): its verifier returns logits and `turn` gets the sampler
def test_a_turn_with_a_sampler_verifies_a_tree(monkeypatch):
    from kyojin_core.engine import lone as L
    seen = []
    monkeypatch.setattr(L, "run_batch", lambda *a, drafts, **kw: seen.append(drafts[0]) or [NS(emitted=[5])])
    lat = [[(d + 1, .5), (d + 31, .3)] for d in range(15)]
    dp = NS(round=lambda dr, left, **kw: [d + 1 for d in range(15)], tree_sources=lambda depth: (lat[:depth], []), tree_rows=lambda gain, most, own, ran=0: most,
            push=lambda toks: None)
    for rows, kind in ((16, T.DraftTree), (0, list)):                     # 0: this request or this target reads no tree
        L.turn(dp, object(), None, lambda d: NS(tree_rows=rows, launched=lambda tok: None), 7, 99, room=99, sample=S.SampledRows([S.make_pick(MUSE)]))
        assert type(seen[-1]) is kind
    assert len(seen[0]) == 16 and seen[0][0] == 7


@pytest.mark.parametrize("sp,reads", [(None, True), (MUSE, True), (Sampling(temperature=1.0, seed=7), True), (Sampling(temperature=1.0, presence_penalty=.5), False)])
def test_who_reads_a_tree_in_a_stepper_run(sp, reads, monkeypatch):
    from kyojin_core.engine import lone as L
    from kyojin_core.spec.policy import CostModel
    monkeypatch.setattr(L, "rows_for", lambda want, ex, n: want)
    dr = NS(needs_taps=False, head=None, reset=lambda text: None)
    eng = NS(drafter=dr, st=NS(ex=None, stats={}), spec_depth=15, spec_depth_fixed=0, spec_cost=CostModel(), stats={}, _spec_policy=lambda pk: None,
             _be_key=lambda s, pk, ctl: ("k", False), _be_sig=lambda s: None, _feed=lambda s: [1, 2], _verifier=lambda greedy, on_taps, window=False: NS(tree_of="st"))
    run = L.LoneRun(eng, NS(max_new=9, ids=[1, 2], vl=False, rope=None), None if sp is None else S.make_pick(sp), clock=lambda: 0.0, concat=None)
    assert (run.ver.tree_of == "st", getattr(dr, "reads_tree", False)) == (reads, reads)


def test_a_fixed_depth_cuts_its_tree_by_the_measured_prices(monkeypatch):
    from kyojin_core.spec.policy import CostModel, draft_policy

    def policy(ms):
        cm = CostModel()
        cm.seed({r: x / 1e3 for r, x in ms.items()})
        return draft_policy(PolicyDepth(15), 15, cost=cm)
    steep, flat = {1: 18., 8: 26., 12: 32., 16: 32.}, {1: 22., 8: 25.5, 12: 26., 16: 26.}
    hard, easy, own = [.4, .2, .15, .1, .08, .07, .05] + [.04] * 8, [.9] * 15, [.4] * 15
    p = policy(steep)
    assert p.tree_rows(hard, 16, own) == 16                               # no draft timed yet: the chain's own rows
    p.observe(15, 2, 1, 40., draft_ms=7.)
    assert p.tree_rows(hard, 16, own) == 8 and p.tree_rows(easy, 16, own) == 16
    assert p.tree_rows(hard, 16, own[:9]) == 0                            # the end of the request cut the block
    mid = [.5] * 3 + [.4] * 12
    r = policy(steep)
    r.observe(15, 2, 1, 40., draft_ms=7.)
    assert r.tree_rows(mid, 16, own) == 16
    for _ in range(40):                                                   # the same promise, of which the target keeps a twenty-fifth: the narrow pass
        r.tree_rows(mid, 16, own)
        r.observe(4, 1, .25, 40., draft_ms=7.)
    assert r.tree_rows(mid, 16, own) == 8
    q = policy(flat)
    q.observe(15, 2, 1, 33., draft_ms=5.)
    assert q.tree_rows(hard, 16, own) == 16
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")                         # no measured choice at all
    p = policy(steep)
    p.observe(15, 2, 1, 40., draft_ms=7.)
    assert p.tree_rows(hard, 16, own) == 16


@pytest.mark.parametrize("kind", ["gqa", "sliding"])
def test_a_sampled_stepper_round_verifies_trees_on_a_served_pack(kind, tmp_path, monkeypatch):
    """top_k 1 again, through the MLX stepper: branch rows, moved KV rows and the drawn rows give the plain greedy text"""
    path = DT.packs.write(str(tmp_path), kind, next(iter(DT.packs.ST_FORMATS)))[1]
    first, step, _ = DT._mlx(path)
    plain = [first]
    while len(plain) < DT.NEW:
        plain.append(int(step(plain[-1], 0)))
    DT._mlx(path)
    eng, turn = DT._LAST[-1], DT.turn
    rows = S.SampledRows([S.make_pick(Sampling(temperature=1.0, top_k=1))])
    monkeypatch.setattr(DT, "turn", lambda *a, **kw: turn(*a, sample=rows, **kw))
    got, wide, moved = DT._decode(lambda tok, p: eng._verifier(greedy=False), plain, 5, 16)
    assert got == plain and wide >= 4 and moved >= 3
