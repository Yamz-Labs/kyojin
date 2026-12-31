"""sampler numpy top_p candidate path (TOP largest probabilities instead of a full stable argsort): bit for bit the full sort, ties included.
Reference = the same module with TOP = 0 (full sort on every row). torch is not needed."""
import numpy as np
import pytest

from kyojin_core.server.api import Sampling
from kyojin_core.spec import sampler as rn

SPS = [Sampling(0.7, top_p=0.95), Sampling(1.0, top_p=0.9), Sampling(0.7, top_p=0.95, top_k=40), Sampling(0.8, top_p=0.95, top_k=50, min_p=0.02),
       Sampling(1.3, top_p=0.5), Sampling(0.7, top_p=0.99, min_p=0.05)]
IDS = [f"t{s.temperature}_p{s.top_p}_k{s.top_k}_m{s.min_p}" for s in SPS]


def ref_probs(x, sp, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(rn, "TOP", 0)
        return rn.target_probs(x, sp)


def block(seed, V, M=4):
    g = np.random.default_rng(seed)
    spread = (8.0, 4.0, 2.0, 0.5)[seed % 4]                        # concentrated ... flat (the flat ones take the full sort)
    x = g.standard_normal((M, V)) * spread
    if seed % 3 == 0:
        x = np.round(x, 1)                                          # many exact ties inside the candidates
    return x.astype(np.float32)


@pytest.mark.parametrize("V,n", [(4000, 60), (201216, 4)])
@pytest.mark.parametrize("sp", SPS, ids=IDS)
def test_rows_equal_the_full_sort_bitwise(sp, V, n, monkeypatch):
    rn.TOPP_COUNTS.update(cand=0, full=0)
    for s in range(n):
        x = block(s, V)
        a = rn.target_probs(x, sp)
        b = ref_probs(x, sp, monkeypatch)
        assert a.dtype == b.dtype and np.array_equal(a, b), (s, np.flatnonzero((a != b).any(-1)))
    assert rn.TOPP_COUNTS["cand"] > 0                                    # the candidate path ran (not only fallbacks)


@pytest.mark.parametrize("V,rounds", [(4000, 120), (201216, 6)])
@pytest.mark.parametrize("sp", SPS, ids=IDS)
def test_host_row_and_np_pick_draws_equal_the_full_sort(sp, V, rounds, monkeypatch):
    """the draws of a verified round and the uniform stream, old (full sort) vs new, same seeds"""
    def run(top):
        monkeypatch.setattr(rn, "TOP", top)
        ck, out = rn.make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=7)), []
        for s in range(rounds):
            x = block(1000 + s, V, M=4)
            p0 = rn.target_probs(x[0], sp)
            drafts = [int(np.argmax(p0)), int(np.argsort(-p0, kind="stable")[1]), s % V]   # good, medium, bad
            out.append(rn.host_row(x, drafts, ck))
            ck.took(len(out[-1]))
        pk = rn.make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=5))
        out += [pk(block(2000 + s, V, M=2)) for s in range(rounds)]
        return out, ck.units(1)[0].random(), pk.rng.random()
    new, old = run(1024), run(0)
    assert new == old
    acc = [len(t) - 1 for t in new[0][:rounds]]
    assert any(n > 0 for n in acc) and any(n < 3 for n in acc)      # accepts and rejects both exercised


def test_boundary_ties_outside_the_top_are_taken_in_index_order(monkeypatch):
    """the TOP-th probability ties tokens past TOP (bf16 logits: ~40 exact ties at the 1024th on a real row): all of them join the set in
    ascending index, exactly the stable sort's order; a tie wider than 4 TOP takes the full sort"""
    monkeypatch.setattr(rn, "TOP", 8)
    V = 4000
    x = np.full((1, V), -30.0, dtype=np.float32)
    x[0, 3000:3007] = np.linspace(6.0, 4.0, 7)                      # 7 distinct leaders
    tied = [120, 900, 2500, 3500, 3999]
    x[0, tied] = 3.0                                                # the 8th value, tied 5 ways (4 of them past TOP)
    sp = Sampling(1.0, top_p=0.97)
    rn.TOPP_COUNTS.update(cand=0, full=0)
    a = rn.target_probs(x, sp)
    assert rn.TOPP_COUNTS == {"cand": 1, "full": 0}
    assert np.array_equal(a, ref_probs(x, sp, monkeypatch))
    kept = [i for i in tied if a[0, i] > 0]
    assert 0 < len(kept) < len(tied) and kept == tied[:len(kept)]   # the cut falls inside the tie: the lowest indices are kept
    x[0, 1000:1040] = 3.0                                           # 45 tied at the boundary > 4 TOP: the full sort, same law
    rn.TOPP_COUNTS.update(cand=0, full=0)
    a = rn.target_probs(x, sp)
    assert rn.TOPP_COUNTS == {"cand": 0, "full": 1} and np.array_equal(a, ref_probs(x, sp, monkeypatch))


def test_bf16_logits_take_the_candidate_path(monkeypatch):
    """bf16-valued logits (what the MLX model returns) at V = 201216: boundary ties everywhere, still the candidate path, bit for bit"""
    g = np.random.default_rng(4)
    x = g.standard_normal((4, 201216)).astype(np.float32) * 6
    x = (x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)   # truncate to bf16 values
    sp = Sampling(0.7, top_p=0.95)
    rn.TOPP_COUNTS.update(cand=0, full=0)
    a = rn.target_probs(x, sp)
    assert rn.TOPP_COUNTS == {"cand": 4, "full": 0} and np.array_equal(a, ref_probs(x, sp, monkeypatch))


def test_short_candidate_mass_takes_the_full_sort(monkeypatch):
    monkeypatch.setattr(rn, "TOP", 16)
    x = np.zeros((2, 4000), dtype=np.float32)                       # flat: 16 candidates hold 0.4 % of the mass
    x[1, :20] = 30.0                                                 # concentrated: the cut is inside the candidates
    sp = Sampling(1.0, top_p=0.9)
    rn.TOPP_COUNTS.update(cand=0, full=0)
    a = rn.target_probs(x, sp)
    assert rn.TOPP_COUNTS == {"cand": 1, "full": 1}                      # row 0 short mass; row 1: the 20 tied leaders are the set
    assert np.array_equal(a, ref_probs(x, sp, monkeypatch)) and (a[0] > 0).sum() > 3000 and (a[1] > 0).sum() == 18
    x[1, :20] = np.linspace(30.0, 28.0, 20)
    rn.TOPP_COUNTS.update(cand=0, full=0)
    a = rn.target_probs(x, sp)
    assert rn.TOPP_COUNTS == {"cand": 1, "full": 1} and np.array_equal(a, ref_probs(x, sp, monkeypatch))


def test_zeroed_tail_fits_the_set_whatever_the_mass(monkeypatch):
    """top_k / min_p zero all but a few tokens: every nonzero one is a candidate, the zeros stay zero on both paths (even below the mass)"""
    monkeypatch.setattr(rn, "TOP", 16)
    x = np.zeros((1, 4000), dtype=np.float32)
    x[0, 100:110] = 1.0                                              # 12 nonzero after top_k 12, fewer than TOP: b = 0
    x[0, 2000:2002] = 0.5
    sp = Sampling(1.0, top_p=0.95, top_k=12)
    rn.TOPP_COUNTS.update(cand=0, full=0)
    a = rn.target_probs(x, sp)
    assert rn.TOPP_COUNTS == {"cand": 1, "full": 0} and np.array_equal(a, ref_probs(x, sp, monkeypatch))


def test_small_vocab_and_kill_switch(monkeypatch):
    x = block(3, 600)
    sp = Sampling(0.7, top_p=0.9)
    for top in (1024, 0):                                           # V <= TOP and TOP = 0: the full sort
        monkeypatch.setattr(rn, "TOP", top)
        rn.TOPP_COUNTS.update(cand=0, full=0)
        rn.target_probs(x, sp)
        assert rn.TOPP_COUNTS == {"cand": 0, "full": 4}
