"""CopyIndex (spec/copy_index.py): one numpy copy-context index for every drafter/controller. CPU only (numpy).
Checks the V1 match selection, the gufo K/M copy gate + divergence checkpoint resume, and rebase/truncate equivalence."""
import random

import numpy as np

from kyojin_core.spec.copy_index import CopyIndex
from kyojin_core.spec.drafters import CopyDrafter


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


def scan(ids, n, k, cmin):
    """full scan: newest j with ids[j-n:j] == suffix, continuation ids[j:j+k] cut to the older occurrence's agreement"""
    L = len(ids)
    if L < n + 1:
        return []
    suf = ids[L - n:]
    js = [j for j in range(L - 1, n - 1, -1) if ids[j - n:j] == suf]
    if not js:
        return []
    c = ids[js[0]:js[0] + k]
    if cmin and len(js) > 1:
        a = 0
        while a < len(c) and ids[js[1] + a] == c[a]:
            a += 1
        if a < len(c):
            c = c[:a] if a >= cmin else []
    return c


def test_match_equals_reference_and_truncate_roundtrip():
    rnd = random.Random(1)
    for _ in range(200):
        ids = [rnd.randint(0, 4) for _ in range(rnd.randint(5, 120))]
        ix = CopyIndex((4, 3), min_match=1)
        ix.push(ids[:3]); ix.push(ids[3:])
        assert ix.match(5, chain=10 ** 6) == _ref(ids, 5)
        k = rnd.randint(0, len(ids))
        ix.truncate(k)
        r = CopyIndex((4, 3), min_match=1); r.push(ids[:k])
        assert ix.same_state(r) and ix.match(5, chain=10 ** 6) == r.match(5, chain=10 ** 6)


def test_match_info_equals_a_full_scan_through_push_and_truncate():
    for seed in range(4):
        r = random.Random(seed)
        base = [r.randrange(6) for _ in range(30)]
        ids = base + [r.randrange(6) for _ in range(5)] + base[:25]
        ix = CopyIndex(4, min_match=4); ix.reset(ids[:10])
        for t in ids[10:]:
            ix.push([t])
            cur = ix.ids.tolist()
            for k, cmin in ((7, 0), (7, 3), (2, 0)):
                mi = ix.match_info(k, cmin)
                assert (mi[0] if mi else []) == scan(cur, 4, k, cmin)
                if mi is not None:
                    assert mi[2] >= 4 and 0 < mi[1] <= len(cur)


def test_rebase_equals_a_fresh_index_for_repeated_and_random_sequences():
    for seed in range(6):
        rnd = random.Random(seed)
        V = 6 if seed % 2 else 40
        old = [rnd.randrange(V) for _ in range(rnd.randrange(30, 300))]
        for cached, extra in ((0, 9), (1, 9), (4, 0), (4, 9), (len(old) // 3, 30), (len(old), 0)):
            new = old[:cached] + [rnd.randrange(V) for _ in range(extra)]
            a = CopyIndex((4, 3), min_match=1)
            a.reset(old[:len(old) // 2]); a.push(old[len(old) // 2:])
            a.rebase(new, cached)
            ref = CopyIndex((4, 3), min_match=1); ref.reset(new)
            assert a.same_state(ref) and a.match(7) == ref.match(7)


def test_gufo_copy_rule_match_k_and_continuation_m():
    src = list(range(1, 21)) + [501, 502, 503, 504]
    query = [99, 99] + list(range(1, 21))             # 20-token matched context, 4-token continuation
    ix = CopyIndex((3,), min_match=12, min_draft=1); ix.reset(src + query)
    assert ix.find(4) == [501, 502, 503, 504]         # K=12 satisfied
    # K=30: the 20-token context is below K -> no copy (caller falls through to the head)
    ix2 = CopyIndex((3,), min_match=30, min_draft=1); ix2.reset(src + query)
    assert ix2.find(4) == []
    # continuation shorter than M -> no copy
    ix3 = CopyIndex((3,), min_match=12, min_draft=5); ix3.reset(src + query)
    assert ix3.find(4) == [] and ix3.find(4, min_draft=4) == [501, 502, 503, 504]
    # same match through match_info (SpecController path)
    mi = ix3.match_info(4, 0, min_match=12)
    assert mi and mi[0] == [501, 502, 503, 504] and mi[2] >= 12


def test_divergence_checkpoint_enables_shorter_resume_and_clears_on_a_rejected_copy():
    # source occurrence: context [1..8] then continuation [20,21,22,23]
    # query suffix [4,5,6,7,8] matches only m=5 tokens backwards (< min_match=8)
    ids = list(range(1, 9)) + [20, 21, 22, 23] + [99, 4, 5, 6, 7, 8]
    ix = CopyIndex((3,), min_match=8, min_draft=2, resume_min=3, resume_window=512, resume_back=8)
    ix.reset(ids)
    assert ix.match_info(4, 0) is None                # short 5-token match: not enough outside the resume window
    assert ix.checkpoint(8, 4, 2) == 10               # kept 2/4 -> source continues at 8+2
    mi = ix.match_info(4, 0)
    assert mi and mi[0] == [20, 21, 22, 23] and mi[2] == 5 and mi[1] == 10
    # a copy keeping fewer than half clears the checkpoint: the short match is refused again
    assert ix.checkpoint(8, 7, 3) == -1
    assert ix.match_info(4, 0) is None
    # a full copy keeps the checkpoint at source + accepted; a far-away checkpoint does not rescue this source
    assert ix.checkpoint(8, 4, 4) == 12
    assert ix.match_info(4, 0) is not None
    assert ix.checkpoint(8 + 1000, 4, 4) == 1012
    assert ix.match_info(4, 0) is None
    ix.reset(ids)
    assert ix.resume == -1 and ix.match_info(4, 0) is None


def test_copy_drafter_lookup_default_matches_short_3gram_not_only_12():
    """regression (hy4 served spec): the lookup-only CopyDrafter default is the old prompt-lookup rule (any exact 3/2-gram),
    not CopyIndex.kMinMatch=12 (which silently stopped drafting on prompts without a 12-token match)."""
    d = CopyDrafter()
    d.reset([1, 2, 3, 4, 5, 1, 2, 3])
    assert d.propose(3) == []                          # first speculative step copies nothing
    d.push([4])
    assert d.propose(3) == [5, 1, 2]                   # 3-gram [2,3,4] -> 5,1,2: only a 4-token backward match, < 12


def test_copy_drafter_uses_copy_index_and_copies_nothing_on_the_first_step():
    d = CopyDrafter()
    assert d.ix is not None and isinstance(d.ix, CopyIndex)
    p = list(range(1, 9)) * 4
    d.reset(p)
    assert d.propose(4) == []                          # first speculative step copies nothing
    d.push([1])
    out = d.propose(4)
    assert out and out == [2, 3, 4, 5]
    copy_only = CopyDrafter(copy_only=True)
    assert copy_only.copy_only and copy_only.ix is None and copy_only.propose(4) == []


def test_capacity_buffers_match_fresh_reset_after_random_ops():
    """push/truncate/rebase on the doubling buffers always equal a fresh reset() of the same tokens (state + matches)."""
    import random
    rng = random.Random(7)
    for ng in ((3,), (16, 4, 3)):
        ix = CopyIndex(ngrams=ng, min_match=5)
        cur = []
        for _ in range(120):
            op = rng.random()
            if op < 0.6:
                x = [rng.randrange(9) for _ in range(rng.choice([1, 4, 8, 70]))]
                ix.push(x)
                cur += x
            elif op < 0.8:
                k = rng.randrange(0, len(cur) + 2)
                ix.truncate(k)
                cur = cur[:k]
            else:
                c = rng.randrange(0, len(cur) + 1)
                cur = cur[:c] + [rng.randrange(9) for _ in range(rng.randrange(0, 20))]
                ix.rebase(cur, c)
            ref = CopyIndex(ngrams=ng, min_match=5)
            ref.reset(cur)
            assert ix.same_state(ref) and ix.ids.tolist() == cur
            assert ix.match_info(8) == ref.match_info(8)
