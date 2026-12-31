# SPDX-License-Identifier: MIT
"""The drafter of a sampled request ranks its candidates with the noise the target will draw with (sampler.Pick.foresee, spec/draft_rank): it changes which
rows are read, never the draw. CPU only."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import draft_rank as DR  # noqa: E402
from kyojin_core.spec import head_ops as HO  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402
from kyojin_core.spec import tree as T  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextHead  # noqa: E402

V, K, STEPS = 40, 8, 5
AB = (1.0, .5)


def _table(seed=0):
    """(table [STEPS, K + K * K] as select_edges gives it, the target logits [STEPS, V] whose law it is: every row of a position the same)"""
    lg = 2.0 * torch.randn(STEPS, V, generator=torch.Generator().manual_seed(seed))
    ids = lg.topk(K, -1).indices
    p = torch.softmax(lg.gather(1, ids), -1)
    return torch.cat([ids.float(), p[:, None].expand(-1, K, -1).reshape(STEPS, -1)], -1), lg


def _pick(seed):
    pk = S.make_pick(Sampling(temperature=1.0, top_p=1.0, top_k=K, seed=seed))
    pk.noise([0], V, torch.device("cpu"))
    return pk


class _Head:
    """the shared head's ranking surface (ContextHead)"""
    BEHIND, ahead, picks, trust, _shown = True, None, (), None, ()
    rank_with, learn_drawn, shown, foresee = ContextHead.rank_with, ContextHead.learn_drawn, ContextHead.shown, ContextHead.foresee
    _read_ranked = ContextHead._read_ranked


def test_the_draw_is_found_more_often_and_is_the_same_draw():
    plain = seen = 0
    for seed in range(200):
        tab, lg = _table(seed)
        pk, ref = _pick(seed), _pick(seed)
        ids, p = HO.edges_of(DR.foreseen(pk.foresee(tab, K, AB), K)[0].numpy())
        assert (ids == HO.edges_of(tab.numpy())[0]).all() and abs(p.sum(-1) - 1).max() < 1e-5
        draws = S.race(lg, pk.noise(range(STEPS), V, lg.device), pk.sp)
        assert torch.equal(draws, S.race(lg, ref.noise(range(STEPS), V, lg.device), ref.sp))
        got = draws.numpy()
        plain += (ids[:, 0] == got).sum()                              # candidate 0 = the likeliest one
        seen += (ids[range(STEPS), p[:, 0].argmax(-1)] == got).sum()
    assert seen > 1.4 * plain


def test_a_draft_queued_behind_a_pass_meets_the_noise_of_its_own_positions():
    """start: a device scalar, the tokens the round under way will emit; after `took` the same positions start at 0"""
    tab, _ = _table()
    pk = _pick(3)
    ahead = pk.foresee(tab, K, AB, torch.tensor(4), 6)
    pk.took(4)
    assert torch.equal(ahead, pk.foresee(tab, K, AB)) and not torch.equal(ahead[:, :tab.shape[1]], tab)


def test_a_cold_law_follows_the_drafter_and_no_race_leaves_the_table():
    tab, _ = _table()
    cold = HO.edges_of(DR.foreseen(DR.foresee(torch, tab, K, torch.rand(STEPS, K) + .1, 1e-3, AB), K)[0].numpy())[1]
    assert (cold.argmax(-1) == HO.edges_of(tab.numpy())[1].argmax(-1)).all()
    pk = S.make_pick(Sampling(temperature=1.0, seed=1))
    assert pk.foresee(tab, K, AB) is tab                               # no draw yet: the width of a noise row is not known


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_short_draw_is_the_draw_of_the_whole_row(dtype):
    """race_topk against the law written out over all the ids; bf16 rows are full of equal scores, at the k-th place too"""
    gen, n, wide, off = torch.Generator().manual_seed(4), 0, 3000, 0
    for t in range(60):
        lg = (3.0 * torch.randn(16, wide, generator=gen)).to(dtype)
        noise = torch.empty(16, wide).exponential_(1.0, generator=gen)
        for sp in (Sampling(temperature=1.0, top_p=.95, top_k=64), Sampling(temperature=.6, top_p=.9, top_k=20, min_p=.05)):
            whole = (S.target_probs(lg, sp) / noise).argmax(-1)
            off += int((S.race(lg, noise, sp) != whole).sum())
            n += 16
    assert off <= n // 1000                                          # the cut and the race both round once: a tie of the last bit may go either way
    lg[3] = float("nan")
    assert S.race(lg, noise, sp)[3] == S.NO_TOKEN


def test_a_fixed_block_says_what_width_its_next_pass_takes():
    """a sampled block drafter has no controller: the pass queued behind its next draft still needs a width (engine/lone.SessionRun.round)"""
    from kyojin_core.spec.adapt import PolicyDepth
    from kyojin_core.spec.policy import DraftPolicy
    p = DraftPolicy(PolicyDepth(15))
    assert p.next_rows == 0 and p.tree_rows([.5] * 15, 16, [.4] * 15) == 16 and p.next_rows == 16
    assert p.tree_rows([.5] * 15, 16, [.4] * 15, ran=16) == 16 and p.promised == 7.5
    assert p.tree_rows([.5] * 15, 16, [.4] * 9, ran=16) == 0 and p.next_rows == 0 and p.promised == 7.5      # the end of the request cut the block


@pytest.mark.parametrize("ends", ["length", "caller", "error"])
def test_the_head_forgets_the_noise_of_a_request_that_left(ends):
    """the head is shared by the sessions: a batch where one session drafts takes the same pass, and would rank its candidates with a finished request's noise"""
    from kyojin_core.engine.lone import SessionRun
    from kyojin_core.spec.graph_spec import _SoloState
    head = _Head()
    dec = _SoloState()
    dec.__dict__.update(dr=NS(head=head), ex=None, graph=False, n=0, taps=(), t_decode=0.0, sync=lambda: None)
    run = SessionRun(dec, [1, 2], 3, None, 6, (), _pick(0), ctx_bound=0)
    run._arm = lambda: setattr(run, "dp", NS(close=lambda: None, stats=dict))
    seen = []

    def one():
        dec.arm_ahead(0, 9, run.pick)
        seen.append(head.foresee)
        if ends == "error":
            raise RuntimeError("the pass died")
        return [5]
    run.round = one
    if ends == "error":
        with pytest.raises(RuntimeError):
            run.run()
    else:
        run.run((lambda toks: True) if ends == "caller" else None)
    assert seen[0] == run.pick.foresee and head.foresee is None and head.ahead is None


# ---- the law: whatever is drafted and however the drafts are ranked, a seed has plain sampling's text ----
TV, TD = 24, 5
_g = torch.Generator().manual_seed(1)
TARGET = 2.0 * torch.randn(TV, TV, TV, generator=_g)
DRAFT = TARGET + torch.randn(TV, TV, TV, generator=_g)                  # a drafter wrong by a unit normal
MODES = ("plain", "tree", "foresee", "mix")


def _drafter_table(hist):
    """select_edges' shape: TD steps, K candidates each, p after each candidate of the step before"""
    a, b = hist[-2], hist[-1]
    ids, ps, prev = [], [], [b] * K
    for d in range(TD):
        lg = torch.stack([DRAFT[a if d == 0 else b, x] for x in prev])
        c = lg.mean(0).topk(K).indices
        ids.append(c.tolist())
        ps.append(torch.softmax(lg[:, c], -1))
        prev = c.tolist()
    return torch.cat([torch.tensor(ids).float(), torch.stack(ps).reshape(TD, -1)], -1)


class _Lazy:
    """the Mac side of a round: numpy tables ranked on the host, rows drawn by the Metal Gumbel kernels"""

    def __init__(self, sp, seed):
        self.mx = pytest.importorskip("mlx.core")
        self.pick = S.make_pick(sp)
        self.pick.krng = np.random.default_rng(seed)                   # keys a test can replay (a served request takes fresh ones)
        self.pick.__dict__["gumbel"] = True

    def table(self, tab):
        return tab.numpy()

    def rows(self, lg):
        return self.mx.array(lg.numpy())


class _Eager:
    def __init__(self, sp, seed):
        self.pick = S.make_pick(Sampling(**{**{k: getattr(sp, k) for k in ("temperature", "top_p", "top_k", "min_p")}, "seed": seed}))
        self.pick.noise([0], TV, torch.device("cpu"))                  # the width of a noise row (the position's row stays for its draw)

    def table(self, tab):
        return tab

    def rows(self, lg):
        return lg


def _run(side, sp, seed, n, mode):
    """the n tokens of one request -> (text, tokens a round). mix: a random mode every round, and drafts that are ranked and thrown away"""
    c, head, rnd = side(sp, seed), _Head(), np.random.default_rng(5)
    pk, hist, kept, rounds = c.pick, [0, 1], 0, 0
    sr = S.SampledRows([pk])
    while len(hist) < n + 2:
        m = mode if mode != "mix" else str(rnd.choice(["plain", "tree", "foresee", "thrown"]))
        if m == "plain":
            hist.append(pk(c.rows(TARGET[hist[-2], hist[-1]][None])))
            continue
        tab = c.table(_drafter_table(hist))
        head.rank_with(pk if m in ("foresee", "thrown") else None)
        if head.foresee is not None:
            tab, aux = DR.foreseen(head.foresee(tab, K, head.trust.ab), K)
            if aux is not None:
                head._shown = [(np.asarray(tab[:, :K]).astype(np.int64), np.asarray(aux))]
        if m == "thrown":
            head.rank_with(None)
            continue
        ids, p = HO.edges_of(np.asarray(tab))
        t = T.build(hist[-1], (), T.Lattice(ids, p), rows=8).pad(8)

        def context(r):
            o = []
            while r >= 0:
                o.append(t[r])
                r = t.parent[r]
            return (hist[:-1] + o[::-1])[-2:]
        lg = torch.stack([TARGET[tuple(context(r))] for r in range(len(t))])
        am = sr.tokens(NS(logits=[c.rows(lg)]), [t], 0)
        path = t.walk(am)
        out = [t[r] for r in path[1:]] + [am[path[-1]]]
        sr.took(0, len(path))
        head.learn_drawn(out)
        hist += out
        kept, rounds = kept + len(path), rounds + 1
    return hist[2:n + 2], kept / max(rounds, 1)


LAWS = (dict(temperature=1.0, top_p=.95, top_k=8), dict(temperature=.7), dict(temperature=1.0, top_p=.9, top_k=6, min_p=.05))


@pytest.mark.parametrize("side", [_Eager, _Lazy], ids=["race", "gumbel"])
@pytest.mark.parametrize("law", LAWS)
def test_a_seed_has_one_text_however_it_was_drafted(side, law):
    kept = {m: [] for m in MODES}
    for seed in range(12):
        texts = {}
        for m in MODES:
            texts[m], k = _run(side, Sampling(**law), seed, 40, m)
            kept[m].append(k)
        assert all(t == texts["plain"] for t in texts.values()), (seed, texts)
    assert np.mean(kept["foresee"]) > np.mean(kept["tree"])


@pytest.mark.parametrize("side", [_Eager, _Lazy], ids=["race", "gumbel"])
def test_the_text_of_ranked_drafts_has_the_law_of_plain_sampling(side):
    """two-token texts of many seeds, drafts ranked with the noise: the target's own probabilities (chi2)"""
    from tests.spec.test_rejection_sampling import check_dist
    sp, n = Sampling(**LAWS[0]), 4000
    count = torch.zeros(TV * TV)
    for seed in range(n):
        h, _ = _run(side, sp, seed, 2, "foresee")
        count[h[0] * TV + h[1]] += 1
    first = S.target_probs(TARGET[0, 1], sp).double()
    then = S.target_probs(TARGET[1], sp).double()
    check_dist(count, (first[:, None] * then).reshape(-1))


@pytest.mark.parametrize("law", [dict(temperature=1.0, top_p=.95, top_k=64), dict(temperature=.6, top_p=.9)])
def test_gumbel_race_is_the_kernels_noise_and_one_stream_at_any_width(law):
    """a large vocabulary: the plain step's kernel, the verify rows and argmax(p / gumbel_race) draw the same token for the same key, past one launch too"""
    mx = pytest.importorskip("mlx.core")
    sp, V_, n = Sampling(**law), 20000, 24
    lg = 3.0 * torch.randn(n, V_, generator=torch.Generator().manual_seed(7))
    a, b = S.make_pick(sp), S.make_pick(sp)
    for pk in (a, b):
        pk.krng = np.random.default_rng(3)
        pk.__dict__["gumbel"] = True
    keys = a.keys_for(range(n))[:, 4:]
    race = S.gumbel_race(np.broadcast_to(np.arange(V_), (n, V_)), keys)
    want = (S.target_probs(lg, sp).numpy() / race).argmax(-1).tolist()
    got = S.target_row(mx.array(lg.numpy()), [0] * (n - 1), a)
    assert got.tolist() == want
    steps = []
    for i in range(n):
        steps.append(b(mx.array(lg[i:i + 1].numpy())))
    assert steps == want


def test_trust_is_learned_from_the_draws_and_replays_bit_for_bit():
    """the drafter is wrong by a unit normal: the fit leaves neutral for what the draws show, the same way every time; a token no candidate holds ends the walk"""
    def fit():
        tr, rng = DR.DraftTrust(), np.random.default_rng(0)
        for _ in range(3000):
            target = 2.0 * rng.standard_normal(16)
            q = np.exp(target + rng.standard_normal(16))
            q /= q.sum()
            e = rng.exponential(size=16)
            tr.see(np.stack([np.log(q), -np.log(e)]), int((np.exp(target) / e).argmax()))
        return tr
    a, b = fit(), fit()
    assert (a.ab == b.ab).all() and .65 < a.ab[0] / a.ab[1] < .95 and a.ab[1] > 1 and a.n == 3000       # E[target | q] = 0.8 log q; knowing the noise sharpens both
    ids = np.arange(3 * K).reshape(3, K)
    aux = np.full((3, K * K + K), 1.0 / K)
    DR.learn(a, ids, aux, [int(ids[0, 2]), 999, int(ids[2, 0])])
    assert a.n == 3001


@pytest.mark.parametrize("lib", ["torch", "mlx"])
def test_the_head_keeps_what_it_learns_from_and_the_tree_reads_the_ranked_table(lib):
    """torch: the captured draft comes ranked from the device (_seen); a traced (mlx) one is ranked on its host read with the keys of its rows"""
    from kyojin_core.spec.heads.block_drafter import BlockDraftHead
    tab, _ = _table()
    head = _Head()
    head.kind, head.sel_k, head.OPS = "selector", K, lib
    head._seen = BlockDraftHead._seen.__get__(head)
    if lib == "mlx":
        mx = pytest.importorskip("mlx.core")
        pk = _Lazy(Sampling(temperature=1.0, top_p=1.0, top_k=K), 3).pick
        head.rank_with(pk)
        out = mx.array(tab.numpy())[None]
    else:
        pk = _pick(3)
        head.rank_with(pk)
        out = head._seen(tab[None])
        assert out.shape[-1] > K * (K + 1) and HO.tree_table(S.get_ops("torch"), head, out, 4)[0].shape[-1] == K * (K + 1)
    chains = BlockDraftHead._keep_tops(head, out, 4)
    ids, aux = head.shown()
    assert (ids == HO.edges_of(tab.numpy())[0]).all() and aux.shape == (STEPS, K * K + K)
    assert np.allclose(aux[:, :K * K], tab[:, K:].numpy())                           # the drafter's own probabilities, not the ranked ones
    assert not np.allclose(head.tops[0].p[0], HO.edges_of(tab.numpy())[1][0])
    head.learn_drawn([int(ids[0, 1])])
    assert head.trust.n == 1 and head.shown() is None and len(chains[0][0]) == STEPS


def test_a_batched_draft_ranks_each_lane_with_its_own_noise():
    """two sampled lanes and a greedy one in one head pass: each sampled lane's chain is the one its lone draft would make, the greedy one's is the
    drafter's own, and every ranked lane hands its table to `learn`"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.spec.heads.block_drafter import BlockDraftHead
    tab, _ = _table()
    head = _Head()
    head.kind, head.sel_k, head.OPS = "selector", K, "mlx"
    picks = [_Lazy(Sampling(temperature=1.0, top_p=1.0, top_k=K), s).pick for s in (3, 4)]
    head.rank_with(picks[0], None, picks[1])
    three = BlockDraftHead._keep_tops(head, mx.array(np.stack([tab.numpy()] * 3)), 1)
    assert head.shown(1) is None and head.shown(0) is not None and head.shown(2) is not None
    for lane, pk in ((0, picks[0]), (2, picks[1]), (1, None)):
        head.rank_with(*((pk,) if pk else ()))
        if pk:
            head.trust = head.trust or DR.DraftTrust()
        one = BlockDraftHead._keep_tops(head, mx.array(tab.numpy())[None], 1)
        assert list(one[0][0]) == list(three[0][lane])
    assert list(three[0][0]) != list(three[0][1])


def test_a_key_keeps_its_position_across_rounds_of_another_stream():
    """what a ranked draft looked at is spent on its own position or, when another stream drew that position, on none"""
    pk = S.make_pick(Sampling(temperature=1.0))
    pk.krng = np.random.default_rng(0)
    seen = pk.keys_for(range(6))[:, 4:].tolist()
    pk.took(2)                                                       # a round emitted two
    pk.align(2)                                                      # the lane joins a batch: nothing moved
    assert pk.keys_for(range(4))[:, 4:].tolist() == seen[2:]
    pk.align(5)                                                      # three plain rounds of the batch
    assert pk.keys_for([0])[:, 4:].tolist() == seen[5:]
    pk.align(5)
    assert pk.keys_for([0])[:, 4:].tolist() == seen[5:]


def test_a_batched_draft_that_fails_leaves_no_noise_on_the_head():
    """the head is shared and a greedy batch never arms it: a failed pass must not leave a dead request's sampler there"""
    head = _Head()

    def boom(*_):
        raise RuntimeError("out of memory")
    head.draft_conf_many = boom
    drs = [NS(head=head, ids=[0], state=NS(n_ctx=0), ranker=_pick(s), shown=None, stats={}) for s in (3, 4)]
    with pytest.raises(RuntimeError):
        HO.batch_propose(drs, 4)
    assert head.picks == ()


def test_a_torch_batch_ranks_each_lane_with_the_race_of_its_rows(tmp_path):
    """two sampled lanes and a greedy one in one block pass of an eager table: each sampled lane meets the race its verify rows will be drawn with (read
    beside its table, spent by none of it), its drafts are its lone ranked drafts, the greedy lane's are the drafter's own, the samplers leave the drafters"""
    from kyojin_core.spec.batch_spec import LoopBatchDraft, learn_ranked, ranked
    from tests.spec import block_pack as BP
    from tests.spec.test_block_draft_many import _slots
    from tests.spec.test_torch_block_drafter import _head
    h = _head(tmp_path, "dflash")
    ds = _slots(h)
    for d in ds:
        d.depth = 4
    S_, K_, cpu = 4, h.sel_k, torch.device("cpu")                    # the rows asked for

    def pick(seed):
        pk = S.make_pick(Sampling(temperature=1.0, seed=seed))
        pk.noise([0], BP.V, cpu)
        return pk
    plain = [d.propose(4) for d in ds]
    h.trust = DR.DraftTrust()
    h.trust.ab = np.array([0.0, 4.0])                                # the race alone orders the candidates
    picks = [pick(3), None, pick(4)]
    bd = LoopBatchDraft(ds)
    with ranked(ds, picks):
        out = bd.run([None] * 3).tolist()
    assert [d.ranker for d in ds] == [None] * 3 and h.picks == ()
    assert out[1] == plain[1] and ds[1].shown is None and (out[0], out[2]) != (plain[0], plain[2])
    seen = [d.shown for d in ds]
    for lane in (0, 2):
        ids, aux = seen[lane]
        race = pick(3 if lane == 0 else 4).noise(range(S_), BP.V, cpu)          # a fresh sampler of the same seed: the rows of positions 0 ..
        assert np.allclose(aux[:, K_ * K_:], -np.log(race.numpy()[np.arange(S_)[:, None], ids]), rtol=1e-5)
        assert torch.equal(picks[lane].noise(range(S_), BP.V, cpu), race)        # still there for the verify rows
        with ranked([ds[lane]], [pick(3 if lane == 0 else 4)]):                  # alone, through the lone draft
            h.rank_with(ds[lane].ranker)
            assert ds[lane].propose(4) == out[lane]
            h.rank_with()
    ds[0].shown, before = seen[0], h.trust.n
    learn_ranked(ds[0], [int(seen[0][0][0, 1])])
    assert h.trust.n == before + 1 and ds[0].shown is None
    learn_ranked(ds[1], [5])
    assert h.trust.n == before + 1


def test_a_batched_round_hands_the_drafting_rows_their_samplers():
    """DeviceVerify's draft step: the drafters rank with the picks of the rows that draft, and forget them"""
    from kyojin_core.spec.batch_runner import DeviceVerify
    seen = {}

    class Bd:
        SUBSET = True
        last_ps = None

        def run(self, pend, who=None):
            seen["rankers"] = [d.ranker for d in drs]
            return torch.zeros((len(pend), 3), dtype=torch.int64)
    drs = [NS(ranker=None, shown="stale") for _ in range(3)]
    picks = [_pick(1), _pick(2), None]
    bc = NS(pend=[1, 1, 1], p0s=[0, 0, 0], picks=picks, drafters=drs, plan=lambda ps: [3, 0, 3], ps=None)
    dv = DeviceVerify.__new__(DeviceVerify)
    dv.bd, dv.last = Bd(), torch.zeros((3, 1), dtype=torch.int64)
    assert dv._drafts(bc, 3).shape == (3, 3)
    assert seen["rankers"] == [picks[0], None, None] and [d.ranker for d in drs] == [None] * 3
    assert [d.shown for d in drs] == [None, "stale", None]                  # the row that makes no draft keeps out of it


def test_a_head_without_ranked_drafts_takes_sampled_lanes():
    """a head with no rank_with (the one over the model's own KV) drafts its top-1 for sampled lanes too, it does not end their requests"""
    from kyojin_core.spec import head_ops as HO
    head = NS(draft_conf_many=lambda sts, anchors, poss, n: ([[7] * n for _ in sts], [[0.5] * n for _ in sts]))
    ds = [NS(head=head, state=NS(n_ctx=0), ids=[1], ranker=_pick(s), shown=None, stats={"calls": 0, "drafted": 0}) for s in (1, 2)]
    toks, ps = HO.batch_propose(ds, 2)
    assert toks == [[7, 7], [7, 7]] and ps == [[0.5, 0.5], [0.5, 0.5]] and [d.shown for d in ds] == [None, None]
