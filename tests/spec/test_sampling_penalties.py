"""presence / frequency / repetition penalties: ONE law (spec/sampler.penalize) for numpy, torch and mlx rows, picked by every picker."""
import numpy as np
import pytest

from kyojin_core.server.api import Sampling
from kyojin_core.server.app import parse_sampling
from kyojin_core.spec import sampler as S

V = 64
LG = np.random.default_rng(3).normal(size=V).astype(np.float32) * 2


def ref(x, seen, pres, freq, rep):
    x = x.copy()
    for t in set(seen):
        x[t] = x[t] / rep if x[t] > 0 else x[t] * rep
    for t in seen:
        x[t] -= freq
    for t in set(seen):
        x[t] -= pres
    return x


def sp(**k):
    s = Sampling(temperature=1.0, **k)
    s.seen.extend([3, 3, 7, 40])
    return s


def test_neutral_is_untouched():
    s = Sampling(temperature=1.0)
    assert not s.penalized and Sampling(temperature=0.0).greedy
    assert np.array_equal(S.target_probs(LG, s), S.target_probs(LG, Sampling(temperature=1.0, repetition_penalty=1.0)))


def test_numpy_matches_reference():
    s = sp(presence_penalty=0.7, frequency_penalty=0.3, repetition_penalty=1.4)
    assert np.allclose(S.penalize(LG, s.seen, s), ref(LG, s.seen, 0.7, 0.3, 1.4), atol=1e-6)
    assert not Sampling(temperature=0.0, presence_penalty=0.1).greedy       # a penalized request is drawn, not argmaxed


def test_torch_equals_numpy():
    torch = pytest.importorskip("torch")
    s = sp(presence_penalty=0.7, frequency_penalty=0.3, repetition_penalty=1.4)
    a = S.penalize(LG, s.seen, s)
    b = S.penalize(torch.from_numpy(LG), s.seen, s).numpy()
    assert np.allclose(a, b, atol=1e-6)
    assert np.allclose(S.target_probs(LG, s), S.target_probs(torch.from_numpy(LG), s).numpy(), atol=1e-5)


def test_mlx_equals_numpy():
    mx = pytest.importorskip("mlx.core")
    s = sp(presence_penalty=0.7, frequency_penalty=0.3, repetition_penalty=1.4)
    a = S.penalize(LG, s.seen, s)
    b = np.array(S.penalize(mx.array(LG), s.seen, s))
    assert np.allclose(a, b, atol=1e-6)
    assert np.allclose(S.target_probs(LG, s), np.array(S.target_probs(mx.array(LG)[None], s)), atol=1e-5)


def test_pick_records_and_never_repeats_under_a_huge_penalty():
    s = Sampling(temperature=0.0, presence_penalty=2.0, repetition_penalty=1.0, seed=1)
    big = np.zeros(8, dtype=np.float32)
    big[0] = 1.0                                                     # greedy would say 0 forever
    pick = S.make_pick(s)
    out = [pick(big[None]) for _ in range(2)]
    assert out[0] == 0 and out[1] != 0 and s.seen == out                # 0 is drawn once, then its logit 1 - 2 < the rest
    assert not S.sampled_spec(pick)


def test_parse_sampling_accepts_and_bounds():
    p = parse_sampling({"presence_penalty": 0.5, "frequency_penalty": -0.2, "repeat_penalty": 1.3})
    assert (p.presence_penalty, p.frequency_penalty, p.repetition_penalty) == (0.5, -0.2, 1.3) and p.penalized
    assert parse_sampling({"repetition_penalty": 1.1}).repetition_penalty == 1.1
    d = parse_sampling({}, {"presence_penalty": 0.4, "repetition_penalty": 1.05})
    assert (d.presence_penalty, d.repetition_penalty) == (0.4, 1.05)
    assert parse_sampling({"presence_penalty": 0}, {"presence_penalty": 0.4}).presence_penalty == 0
    for bad in ({"presence_penalty": 3}, {"repetition_penalty": 0}, {"frequency_penalty": "x"}):
        with pytest.raises(Exception):
            parse_sampling(bad)


def test_batch_rows_use_the_per_slot_penalized_pick():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace as NS

    from kyojin_core.server.batch_engine import pick_rows
    from kyojin_core.server.graph_engine import make_pick
    rows = [torch.zeros(8) for _ in range(3)]
    rows[0][0] = rows[1][0] = rows[2][0] = 1.0
    sps = [Sampling(temperature=0.0, presence_penalty=2.0, seed=1), Sampling(temperature=0.0, presence_penalty=2.0, seed=2), Sampling(temperature=0.5, seed=3)]
    dec = [NS(pick=make_pick(s)) for s in sps]
    assert not S.sampled_spec(dec[0].pick) and S.sampled_spec(dec[2].pick)
    t1 = pick_rows(dec, rows)
    t2 = pick_rows(dec, rows)
    assert t1[:2] == [0, 0] and all(a != 0 for a in t2[:2]) and sps[0].seen == [t1[0], t2[0]] and sps[2].seen == []


def test_cli_defaults_reach_the_defaults_dict():
    import argparse

    from kyojin_core.server import sampling_defaults as D
    ap = argparse.ArgumentParser()
    D.add_args(ap)
    d, src = D.resolve(ap.parse_args(["--default-presence-penalty", "0.5", "--default-repetition-penalty", "1.1"]))
    assert d["presence_penalty"] == 0.5 and d["repetition_penalty"] == 1.1 and src["presence_penalty"] == "flag"
    assert D.effective(d, src)["frequency_penalty"] == {"value": 0.0, "source": "greedy"}
    assert D.check(d) is None


def test_context_window_counts_the_prompt():
    prompt = [5, 6, 7, 5, 6, 7, 9]
    s = Sampling(temperature=1.0, presence_penalty=1.0, repeat_last_n=4)
    S.seed_context(s, prompt)
    assert s.seen == prompt[-4:]                                            # the window is the last N context tokens, prompt included
    assert np.allclose(S.penalize(LG, s.seen, s), ref(LG, prompt[-4:], 1.0, 0.0, 1.0), atol=1e-6)
    s.seen.extend([1, 2])                                                   # generation slides the window
    a = S.penalize(LG, s.seen, s)
    assert np.allclose(a, ref(LG, [6, 7, 9, 1, 2][-4:], 1.0, 0.0, 1.0), atol=1e-6)
    whole = Sampling(temperature=1.0, presence_penalty=1.0, repeat_last_n=-1)
    S.seed_context(whole, prompt)
    assert whole.seen == prompt
    gen = Sampling(temperature=1.0, presence_penalty=1.0, repeat_last_n=0)
    S.seed_context(gen, prompt)
    assert gen.seen == []                                                    # 0 = generated tokens only (the old behaviour)
    neutral = Sampling(temperature=1.0)
    S.seed_context(neutral, prompt)
    assert neutral.seen == [] and neutral.repeat_last_n == 256               # neutral: zero cost, untouched


def test_prompt_copy_is_suppressed_and_equal_across_array_kinds():
    torch = pytest.importorskip("torch")
    s = Sampling(temperature=0.0, presence_penalty=2.0, seed=1, repeat_last_n=-1)
    S.seed_context(s, [0, 1])
    big = np.zeros(8, dtype=np.float32)
    big[0] = 1.0                                                             # greedy would copy the prompt's token 0
    assert S.make_pick(s)(big[None]) != 0
    assert np.allclose(S.target_probs(big, s), S.target_probs(torch.from_numpy(big), s).numpy(), atol=1e-6)


def test_mlx_window_equals_numpy():
    mx = pytest.importorskip("mlx.core")
    s = Sampling(temperature=1.0, repetition_penalty=1.3, repeat_last_n=3)
    S.seed_context(s, [4, 8, 15, 16, 23, 42])
    assert np.allclose(S.penalize(LG, s.seen, s), np.array(S.penalize(mx.array(LG), s.seen, s)), atol=1e-6)


def test_sampled_batch_rows_see_the_prompt_and_parse():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace as NS

    from kyojin_core.server.batch_engine import pick_rows
    from kyojin_core.server.graph_engine import make_pick
    sp_ = parse_sampling({"temperature": 0.0, "presence_penalty": 2.0, "seed": 1, "penalty_last_n": 5})
    assert sp_.repeat_last_n == 5 and parse_sampling({}).repeat_last_n == 256 and parse_sampling({}, {"repeat_last_n": -1}).repeat_last_n == -1
    S.seed_context(sp_, [0, 0, 0])
    row = torch.zeros(8)
    row[0] = 1.0
    assert pick_rows([NS(pick=make_pick(sp_))], [row]) != [0]


def test_ban_excludes_the_repeated_continuation_until_the_draw_leaves_it():
    torch = pytest.importorskip("torch")
    s = Sampling(temperature=0.0, ban=(3, 5))
    assert s.penalized and not s.numeric and not s.greedy
    big = np.zeros(8, dtype=np.float32)
    big[3] = 1.0
    big[5] = 1.0
    assert np.isinf(S.penalize(big, [], s)[3]) and S.penalize(big, [], s)[5] == 1.0
    assert S.penalize(big, [3], s)[5] == -np.inf and S.penalize(big, [3], s)[3] == 1.0   # still on the repeat: the next token is excluded
    assert np.array_equal(S.penalize(big, [4], s), big)                                   # left it: free again
    assert np.array_equal(S.penalize(big, [3, 5], s), big)                                # the repeat is over
    assert np.array_equal(S.penalize(torch.from_numpy(big), [3], s).numpy(), S.penalize(big, [3], s))
    s2 = Sampling(temperature=0.0, ban=(3, 5), presence_penalty=0.5, base=2)
    assert S.penalize(big, [9, 9, 3], s2)[5] == -np.inf                                   # base: the seeded prompt tail does not count as generated
    p = S.make_pick(s)
    assert p(big[None]) == 5 and s.seen == [5]                                           # token 3 excluded at step 0
