"""CopyIndex.match = the V1 n-gram selection (first earlier occurrence matching >= 16 wins, else the longest, ties newest); head default min match 16. CPU only."""
import random
from types import SimpleNamespace

from kyojin_core.spec.lookup_mix import LookupMixDrafter
from kyojin_core.spec.copy_index import CopyIndex


def _ref(ids, depth, ngrams=(4, 3), cap=32):
    L = len(ids)
    for n in sorted(ngrams, reverse=True):
        if L < n:
            continue
        best = (None, 0)
        for j in range(L - 2, n - 2, -1):
            if ids[j + 1 - n:j + 1] == ids[-n:]:
                m = n
                while m < cap and j - m >= 0 and ids[j - m] == ids[L - 1 - m]:
                    m += 1
                if m > best[1]:
                    best = (j, m)
                    if m >= 16:
                        break
        if best[0] is not None:
            return ids[best[0] + 1:best[0] + 1 + depth], best[1]
    return [], 0


def test_match_equals_reference_and_truncate_roundtrip():
    rnd = random.Random(1)
    for _ in range(300):
        ids = [rnd.randint(0, 4) for _ in range(rnd.randint(5, 120))]
        ix = CopyIndex((4, 3))
        ix.push(ids[:3]); ix.push(ids[3:])
        assert ix.match(5, chain=10**6) == _ref(ids, 5)
        k = rnd.randint(0, len(ids))
        ix.truncate(k)
        r = CopyIndex((4, 3)); r.push(ids[:k])
        assert ix.match(5, chain=10**6) == r.match(5, chain=10**6)


def test_head_default_min_match(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_LOOKUP_MIN_MATCH", raising=False)
    h = SimpleNamespace(depth=3, state=SimpleNamespace(n_ctx=0))
    assert LookupMixDrafter(h).min_match == 16 and LookupMixDrafter(None).min_match == 4


def test_witness_len_and_cmin_cut(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_LOOKUP_MIN_MATCH", raising=False)
    pre = list(range(50, 70))                       # 20 shared tokens: match >= 16
    row1 = pre + [1, 2, 3, 91, 92, 93]
    row2 = pre + [1, 2, 3, 81, 82, 83]
    ids = row1 + [5] + row2 + [5] + pre
    ix = CopyIndex((4, 3)); ix.push(ids)
    cont, m = ix.match(6)
    assert m >= 16 and cont[:3] == [1, 2, 3] and cont[3] == 81      # newest occurrence = row2
    assert ix.witness_len(cont) == 3                                  # row1 agrees on 1 2 3 only
    h = SimpleNamespace(depth=3, state=SimpleNamespace(n_ctx=0), propose=lambda k: [9] * k)
    d = LookupMixDrafter(h, max_depth=6)
    d.ix.push(ids)
    assert d.cmin == 3
    assert d.propose(6) == [9] * 3                                    # cut to 3 <= head depth: the head drafts, no padding to the long bucket
    d2 = LookupMixDrafter(h, max_depth=6)
    d2.cmin = 4
    d2.ix.push(ids)
    assert d2.propose(6) == [9] * 3                                   # 3 left < cmin 4: the head drafts


def _head():
    return SimpleNamespace(depth=3, state=SimpleNamespace(n_ctx=0), propose=lambda k: [9] * k)


def test_parasitic_4gram_does_not_kill_a_verbatim_copy():
    """a 4-gram that occurs > 64 times (chain cap) and has an unrelated previous occurrence must not hide / cut a 16-token copy"""
    rnd = random.Random(7)
    uniq = [1000 + i for i in range(16)]                  # the 16-gram to copy (tokens never used elsewhere)
    copy = [2000 + i for i in range(10)]
    tail = [5, 6, 7, 8]                                   # the parasitic 4-gram: ends the uniq run and repeats all over the context
    ids = [rnd.randint(100, 120) for _ in range(40)] + uniq[:12] + tail + copy
    for _ in range(200):
        ids += tail + [rnd.randint(300, 400)]
    ids += uniq[:12] + tail                                # suffix: the 16-gram uniq[:12] + tail occurred once, with `copy` after it
    d = LookupMixDrafter(_head(), max_depth=7)
    d.ix.push(ids)
    out = d.propose(7)
    assert out == copy[:7]                                # the witness is the 16-gram's (none here), not the 4-gram's previous occurrence
    assert d.n_lookup == 1


def test_reset_and_truncate_clear_the_hit():
    d = LookupMixDrafter(_head(), max_depth=7)
    ids = list(range(50, 70)) + [1, 2, 3, 4] + list(range(50, 70))
    d.ix.push(ids)
    d.ix.match(4)
    assert d.ix._hit is not None
    d.ix.truncate(5)
    assert d.ix._hit is None and d.ix.witness_len([1, 2]) == 2
    d.ix.match(4); d.ix.reset(ids)
    assert d.ix._hit is None and d.ix.witness_len([1, 2]) == 2


def test_long_context_match_is_constant_time_and_single_index():
    import time
    rnd = random.Random(3)
    ids = [rnd.randint(0, 50000) for _ in range(131072)]
    ids += ids[1000:1020]
    d = LookupMixDrafter(_head(), max_depth=7)
    assert d.ix.ngrams == (16,)
    d.ix.push(ids)
    t = time.perf_counter()
    for _ in range(200):
        out = d.propose(7)
    assert (time.perf_counter() - t) / 200 < 1e-3
    assert out == ids[1020:1027]


def test_copy_context_priority_drafts_the_whole_matched_span_ahead_of_the_head(monkeypatch):
    """b0b7690e1's replacement: a qualified lookup span (>= ng_cmin) is verified in place of / ahead of the head
    drafter, up to maxd, instead of the 0.5 copy prior cutting it to the value-optimal 3-4 tokens."""
    import json
    import os
    from kyojin_core.spec import policy as P
    tab = json.load(open(os.path.join(os.path.dirname(P.__file__), "tables", "gdn_dense_lr4096_cuda_rtx3090.json")))
    rnd = random.Random(1)
    ctx = [rnd.randint(0, 9999) for _ in range(300)]
    ctx = ctx + ctx[50:80]
    for prior in (-1.0, 0.95):
        monkeypatch.setitem(P.DEFAULTS, "ng_prior", prior)
        cm = P.CostModel(); cm.load(tab)
        c = P.SpecController(head_depth=3, cost=cm)
        c.reset(ctx); c.tok, c.ms = 220.0, 100.0
        c._started = True                              # a request's first speculative step copies nothing
        assert c.decide(7) == "ng"
        assert len(c.cand) == 7
