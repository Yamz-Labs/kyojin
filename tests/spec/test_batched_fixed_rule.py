# SPDX-License-Identifier: MIT
"""spec/lane_rounds.propose_all: a head with a fixed-depth rule of its own (head.cut) drafts in one batched pass exactly what each drafter's propose
would have kept, whether or not the round has a measured BatchLength."""
from kyojin_core.spec.heads.context_drafter import ContextDrafter
from kyojin_core.spec.lane_rounds import propose_all

PS = {1: [0.9, 0.8, 0.1, 0.9, 0.9], 2: [0.2, 0.9, 0.9, 0.9, 0.9]}


class _Head:
    OPS, drafter_name, depth, bound_kind, taps, block, max_draft, draft_more = "torch", "toy", None, None, (), 5, 5, None

    def new_state(self):
        return type("S", (), {"n_ctx": 0})()

    def cut(self, ps):
        return next((i for i, p in enumerate(ps) if p < 0.5), len(ps))

    def draft_conf(self, st, anchor, pos, depth):
        return [anchor * 10 + i for i in range(min(depth, 5))], PS[anchor][:depth]

    def draft(self, st, anchor, pos, depth):
        toks, ps = self.draft_conf(st, anchor, pos, depth)
        return toks[:self.cut(ps)]

    def draft_conf_many(self, sts, anchors, poss, depth):
        got = [self.draft_conf(s, a, p, depth) for s, a, p in zip(sts, anchors, poss)]
        return [t for t, _ in got], [p for _, p in got]


class _Length:
    def cap(self, depth, n):
        raise AssertionError("a fixed rule does not share rows by confidence")

    share = cap


def _drafters(head):
    out = []
    for anchor in (1, 2):
        d = ContextDrafter(head)
        d.ids = [anchor]
        d.state.n_ctx = 0
        out.append(d)
    return out


def test_the_batched_pass_keeps_what_propose_keeps():
    head = _Head()
    for want in ([5, 5], [2, 1], [1, 4]):
        for length in (None, _Length()):
            alone, batched = _drafters(head), _drafters(head)
            want_toks = [d.propose(w) for d, w in zip(alone, want)]
            got, fused = propose_all(batched, want, length, max(want), [99, 99])
            assert fused and got == want_toks
            assert [d.stats for d in batched] == [d.stats for d in alone]
