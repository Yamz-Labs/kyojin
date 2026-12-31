"""Adaptive draft depth. One policy object per request. Inputs: accepted-draft count of each round (and optionally the live concurrency / context);
output: the depth for the next round, 0 = skip drafting this step."""


class PolicyDepth:
    """The draft source owns the draft length (1.x rule: confidence-chain width, n-gram lookup arm); this only caps it by the window
    and the room left. No acceptance EMA: a statistic that cuts the head's own width loses the long confident
    chains (repetitive long context) the head is built to find."""
    def __init__(self, max_depth=4):
        self.max_depth = max_depth

    def next_depth(self, room=1 << 30, ctx_len=0, concurrency=1):
        return max(0, min(self.max_depth, room))

    def update(self, accepted, drafted=None):
        pass


class CooldownDepth:
    """fixed depth with a tokens-per-round cool-down (the torch solo decoder's rule): an EMA of the tokens a
    drafting round emits; below min_rate a round (verify of depth + 1 rows + draft) is slower than plain steps, so the next `back`
    rounds are plain (depth 0) and the back-off doubles (up to 96) while it stays low; above 2.6 it returns to 6."""
    def __init__(self, max_depth=4, min_rate=2.0):
        self.max_depth, self.min_rate = int(max_depth), float(min_rate)
        self.ema, self.cool, self.back = 2.5, 0, 6

    def next_depth(self, room=1 << 30, ctx_len=0, concurrency=1):
        if self.cool > 0:
            self.cool -= 1
            return 0
        return max(0, min(self.max_depth, room))

    def update(self, accepted, drafted=None):
        if not drafted:
            return
        self.ema = 0.7 * self.ema + 0.3 * (accepted + 1)
        if self.ema < self.min_rate:
            self.cool, self.ema, self.back = self.back, 2.5, min(self.back * 2, 96)
        elif self.ema > 2.6:
            self.back = 6


class RateDepth:
    """Depth with the best expected tokens per unit of round cost, for drafters without a confidence head (head.use_depth_gate: DSpark rnn).
    Acceptance a = S / (S + F) from decayed counts (S += accepted drafts, F += 1 when the round rejected one); a round of depth d emits
    tau(d) = 1 + a + ... + a^d tokens for a cost c0 + c1 * d plain steps (depth 0 = a plain step: rate 1). The depth moves only when the best
    rate beats the current one by `hyst`; every `probe`-th round tries min(max_depth, 3) so a low depth can recover.
    Keeps hard / random prose from paying for drafts while predictable code / chat runs at full depth."""

    def __init__(self, max_depth=4, s0=1.5, f0=0.5, alpha=0.2, hyst=0.05, probe=16, c0=1.25, c1=0.14):
        self.max_depth, self.S, self.F, self.alpha, self.hyst, self.probe, self.c0, self.c1 = max_depth, s0, f0, alpha, hyst, probe, c0, c1
        self.cur, self.rounds = max_depth, 0

    def _rate(self, a, d):
        if d == 0:
            return 1.0
        return (1.0 + sum(a ** k for k in range(1, d + 1))) / (self.c0 + self.c1 * d)

    def next_depth(self, room=1 << 30, ctx_len=0, concurrency=1):
        self.rounds += 1
        a = self.S / (self.S + self.F)
        best = max(range(self.max_depth + 1), key=lambda d: self._rate(a, d))
        if best != self.cur and self._rate(a, best) > self._rate(a, self.cur) * (1.0 + self.hyst):
            self.cur = best
        d = self.cur
        if self.probe and self.rounds % self.probe == 0 and d < min(self.max_depth, 3):
            d = min(self.max_depth, 3)
        return max(0, min(d, room))

    def update(self, accepted, drafted=None):
        """after a round: `accepted` of its `drafted` drafts were kept (a round without drafts does not count)"""
        if not drafted:
            return
        self.S = (1.0 - self.alpha) * self.S + accepted
        self.F = (1.0 - self.alpha) * self.F + (1.0 if accepted < drafted else 0.0)
