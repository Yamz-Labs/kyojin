import random
from kyojin_core.spec import CopyDrafter, PolicyDepth, run_batch
from kyojin_core.spec.round import SpecState


class FakeBC:
    """target = a deterministic next-token function of the whole history"""
    def __init__(self, f, hists): self.f, self.hists, self.calls = f, hists, 0
    def spec_verify_bc(self, bc, token_lists):
        self.calls += 1
        am = []
        for hist, toks in zip(self.hists, token_lists):
            h = list(hist[:-1]); row = []
            for t in toks:
                h.append(t); row.append(self.f(h))
            am.append(row)
        class V:
            argmax = am
            @staticmethod
            def commit(acc): pass
        return V


def gen_plain(f, prompt, n):
    h = list(prompt)
    for _ in range(n): h.append(f(h))
    return h[len(prompt):]


def gen_spec(f, prompt, n, drafter=None):
    h = list(prompt)
    d = drafter or CopyDrafter(); d.reset(prompt)
    st = SpecState(d, PolicyDepth())
    out = []
    nxt = f(h); out.append(nxt); h.append(nxt); d.push([nxt])
    be = FakeBC(f, [h])
    while len(out) < n:
        r = run_batch(be, None, [(None, st, out[-1], n - len(out), len(h))])[0]
        for t in r.emitted:
            out.append(t); h.append(t)
    return out[:n], st, be


def f_copy(h):                       # copies the sequence with period 7 from a fixed pattern: lookup-friendly
    return (h[-7] if len(h) > 7 else 1 + len(h)) % 50


def f_rand(h):                       # pseudo random of the history: lookup never right
    return (sum(h[-3:]) * 2654435761 >> 7) % 997


def test_same_tokens_as_plain():
    for f in (f_copy, f_rand):
        p = [random.Random(1).randrange(50) for _ in range(30)]
        a = gen_plain(f, p, 120)
        b, st, _ = gen_spec(f, p, 120)
        assert a == b


def test_lookup_saves_calls_on_repeats():
    p = list(range(1, 8)) * 4
    b, st, tgt = gen_spec(f_copy, p, 120)
    assert st.accepted > 0 and tgt.calls < 120


def test_adapt_backs_off():
    from kyojin_core.spec.adapt import CooldownDepth
    a = CooldownDepth()
    for _ in range(30): a.update(0, drafted=4)
    ds = [a.next_depth() for _ in range(8)]
    assert ds.count(0) >= 5 and a.next_depth(room=0) == 0


def test_batched_rows_equal_plain():
    for f in (f_copy, f_rand):
        prompts = [list(range(1, 8)) * 4, [random.Random(9).randrange(50) for _ in range(30)], list(range(3, 10)) * 3]
        want = [gen_plain(f, p, 90) for p in prompts]
        hists = [list(p) for p in prompts]; outs = [[] for _ in prompts]; sts = []
        for p, h, o in zip(prompts, hists, outs):
            d = CopyDrafter(); d.reset(p); sts.append(SpecState(d, PolicyDepth()))
            t = f(h); o.append(t); h.append(t); d.push([t])
        be = FakeBC(f, hists)
        while min(len(o) for o in outs) < 90:
            items = [(None, st, o[-1], 90 - len(o), len(h)) for st, o, h in zip(sts, outs, hists)]
            res = run_batch(be, None, items)
            for r, o, h in zip(res, outs, hists):
                for t in r.emitted: o.append(t); h.append(t)
        assert [o[:90] for o in outs] == want


def test_sampled_and_stale_rows_stay_plain_and_stop_cut():
    from kyojin_core.spec import Drafter, truncate_at_stop
    assert truncate_at_stop([5, 6, 7, 8], {7}) == ([5, 6, 7], True) and truncate_at_stop([1], {9}) == ([1], False)
    f = f_copy
    p = list(range(1, 8)) * 4

    class Oracle(Drafter):
        calls = 0

        def propose(self, depth):
            Oracle.calls += 1
            return plain[1:1 + depth]

    class BE:
        def spec_verify_bc(s, bc, tl):
            am = []
            for hist, toks in zip(HISTS, tl):
                h = list(hist[:-1]); row = []
                for t in toks: h.append(t); row.append(f(h))
                am.append(row)
            class V:
                argmax = am
                @staticmethod
                def commit(acc): ACC.extend(acc)
            return V
    be = BE()
    plain = gen_plain(f, p, 40)
    HISTS = [list(p) + [plain[0]] for _ in range(3)]
    ACC = []
    st = []
    for i in range(3):
        st.append(SpecState(Oracle(), PolicyDepth(max_depth=3), greedy=(i != 1), stale=(i == 2)))
    items = [(None, s_, plain[0], 20, len(p)) for s_ in st]
    res = run_batch(be, None, items)
    assert Oracle.calls == 1                               # drafts asked only for the eligible row
    assert res[0].drafted == 3 and res[0].accepted == 3 and res[0].emitted == plain[1:5]
    assert res[1].drafted == 0 and res[2].drafted == 0
    assert st[1].plain_rows == 1 and st[2].plain_rows == 1


def test_one_greedy_acceptance_rule():
    from kyojin_core.spec.round import accepted
    assert accepted([], [7]) == 0
    assert accepted([1, 2, 3], [1, 2, 3, 4]) == 3                  # all drafts kept, target[3] = the bonus token
    assert accepted([1, 2, 3], [1, 9, 3, 4]) == 1                  # stops at the first mismatch, later matches do not count
    assert accepted([5], [4, 5]) == 0
