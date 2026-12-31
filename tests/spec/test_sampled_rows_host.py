# SPDX-License-Identifier: MIT
"""spec/sampler: the host draws of a round (seeded requests) run side by side and keep every request's own stream; a round stops
at the first draft its draw refuses, and the uniforms it did not use serve the next round."""
from types import SimpleNamespace

import numpy as np

from kyojin_core.spec import sampler as SM

V, LAWS = 4096, (dict(temperature=0.8), dict(temperature=1.3, top_p=0.9), dict(temperature=1.0, top_k=8), dict(temperature=0.7, min_p=0.05))


def _sp(law):
    return SimpleNamespace(**{**dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=1, numeric=False, penalized=False, ban=(), constraint=None), **law})


def _reference(logits, drafts, sp, rng):
    """the rule written out: one plain draw a token, on as long as it is the draft"""
    out = []
    for i in range(len(drafts) + 1):
        out.append(SM.sample_np(SM.target_probs(logits[i], sp), rng))
        if i < len(drafts) and out[-1] != drafts[i]:
            break
    return out


def test_a_round_of_host_draws_equals_one_request_after_another():
    rng = np.random.default_rng(0)
    picks = [SM.make_pick(_sp({**law, "seed": 10 + i})) for i, law in enumerate(LAWS)]
    alone = [np.random.default_rng(10 + i) for i in range(len(LAWS))]
    rounds, accepted = SM.SampledRows(picks), 0
    for _ in range(40):
        logits = [(rng.standard_normal((4, V)) * 4).astype(np.float32) for _ in LAWS]
        toks = [[7] + [int(t) for t in lg[:int(rng.integers(0, 4))].argmax(-1)] for lg in logits]        # 0 .. 3 drafts
        v = SimpleNamespace(logits=logits)
        for i, pk in enumerate(picks):
            got = rounds.tokens(v, toks, i)
            assert got == _reference(logits[i], toks[i][1:], pk.sp, alone[i])
            rounds.took(i, len(got))
            accepted += len(got) - 1
    assert accepted > 0
    assert [p.units(1)[0].random() for p in picks] == [r.random() for r in alone]    # the streams stand at the same draw
