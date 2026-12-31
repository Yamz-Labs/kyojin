"""Replay of recorded rounds through the real draft policy: at every token of a served answer the head's whole draft and its confidences were kept,
so whatever length a policy picks, what the target accepts is known. Only the clock is modelled (measured ms per pass width)."""
from kyojin_core.spec.breakeven import BreakEvenPrior
from kyojin_core.spec.policy import CostModel, SpecController, draft_policy, policy_config


class Head:
    """a drafter over a recorded answer: rows[i] = [drafts the target accepts at token i, the confidence of each draft in percent]. ms = (fixed, per
    draft) of a draft call; a head that drafts its block in one pass pays only the first. block: its rows, as a served block head declares them (the
    policy then lets the prices alone choose the depth), None for a chain"""

    def __init__(self, rows, ms, block=None):
        self.block = block
        self.rows, self.at, self.have, self.t, self.ms = rows, 0, 0, 0.0, ms

    def _serve(self, n, fixed):
        ps = self.rows[self.at][1:]
        a, self.have = self.have, min(len(ps), self.have + n)
        self.t += (fixed + self.ms[1] * (self.have - a)) / 1e3
        return list(range(a, self.have)), [p / 100 for p in ps[a:self.have]]

    def propose_conf(self, k):
        self.have = 0
        return self._serve(k, self.ms[0])

    def extend_conf(self, n):
        return self._serve(n, self.ms[0] if self.ms[1] else 0.0)


def serve(rows, cost, prior, *, verify, draft, plain, opens, depth, sig, pipe=True):
    """one request -> (ms, tokens, rounds that drafted, drafted, accepted). opens = the drafts the head's first pass gives, verify = {rows: ms},
    pipe: plain stretches run pipelined at `plain` ms a token under BreakEven; else a plain round is a one-row pass and the controller has its own gate"""
    h = Head(rows, draft, block=depth + 1 if opens == depth and not draft[1] else None)
    ctl = SpecController(dict(policy_config(), maxd=depth, ng_match=0), head_depth=opens, cost=cost, conf=True, clock=lambda: h.t)
    dp = draft_policy(None, depth, ctl=ctl, pipe=pipe, one_row_plain=False, prior=prior, key="k", cost=cost, sig=sig)
    end, n = len(rows), [0, 0, 0]
    while h.at < end:
        run = min(dp.plain_run(), end - h.at)
        for k in range(1, run + 1):
            h.t += plain / 1e3
            h.at += 1
            dp.observe_plain(plain, ref=1 < k < run)
        if run:
            continue
        t0 = h.t
        d = dp.round(h, end - h.at)
        t1 = h.t
        a = min(len(d), rows[h.at][0], end - h.at)
        h.t += verify[len(d) + 1] / 1e3
        h.at += a + 1
        dp.observe(len(d), a + 1, a, 1e3 * (h.t - t0), ctl_ms=1e3 * (h.t - t1))
        n = [n[0] + bool(d), n[1] + len(d), n[2] + a]
    dp.close()
    return 1e3 * h.t, end, *n


def serve_all(answers, seed, **kw):
    """the answers one after the other on one engine: the cost table (seeded by a warm-up: {rows: ms}) and the gate's memory go from one to the next"""
    cost, prior = CostModel(), BreakEvenPrior()
    cost.seed({r: ms / 1e3 for r, ms in seed.items()})
    return [serve(t, cost, prior, sig=i, **kw) for i, t in enumerate(answers)]


def speed(got):
    """tokens per second over all the answers"""
    return 1e3 * sum(r[1] for r in got) / sum(r[0] for r in got)


def known_prices(rows, verify, draft):
    """ms of one answer under the rule a policy can at best follow: the pass prices and the text's own rate known from the start, each length bought
    by the head's confidences"""
    rate, ms = 1 / verify[1], 0.0
    for _ in range(12):
        ms, i = 0.0, 0
        while i < len(rows):
            e = reach = 1.0
            best, d = 1 - rate * verify[1], 0
            for j, p in enumerate(rows[i][1:], 1):
                reach *= p / 100
                e += reach
                if e - rate * verify[j + 1] > best:
                    best, d = e - rate * verify[j + 1], j
            ms += draft[0] + draft[1] * d + verify[d + 1]
            i += min(d, rows[i][0]) + 1
        rate = len(rows) / ms
    return ms, len(rows)
