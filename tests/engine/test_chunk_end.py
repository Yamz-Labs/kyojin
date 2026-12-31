"""engine.chunk_end is the one prefill chunk grid: it equals the three per-engine rules it replaced (Tick._prefill_end, MlxEngine._feed_prompt,
mlx_batch lanes) on random prompts, positions, grids and cuts."""
import random

from kyojin_core.engine.chunk import chunk_end


def _tick_old(pos, L, rows, cut):
    end = min(L, pos + max(1, rows))
    return cut if pos < cut < end else end


def _mlx_old(pos, L, C, tail, tcut):
    end = min(L, (pos // C + 1) * C)
    if pos < tail < end:
        end = tail
    if pos < tcut < end:
        end = tcut
    return end


def _lane_old(pos, L, pf_C, C, want, coop_full):
    if coop_full:
        return min(L, (pos // C + 1) * C, *(p for p in want[:1]))
    return min(L, (pos // pf_C + 1) * pf_C, (pos // C + 1) * C, *(p for p in want if p > pos))


def test_chunk_end_equals_the_three_rules_it_replaced():
    rnd = random.Random(7)
    for _ in range(4000):
        L = rnd.randint(1, 5000)
        pos = rnd.randint(0, L - 1)
        C = rnd.choice([1, 7, 64, 512, 2048])
        cuts = sorted(rnd.sample(range(1, L + 1), min(L, rnd.randint(0, 3))))
        cut = rnd.choice([0, rnd.randint(1, L)])
        assert chunk_end(pos, L, cuts=(cut,), step=C) == _tick_old(pos, L, C, cut)
        tail = rnd.choice([0, rnd.randint(1, L)])
        tcut = rnd.choice([0, rnd.randint(1, L)])
        assert chunk_end(pos, L, (C,), sorted({tail, tcut} - {0})) == _mlx_old(pos, L, C, tail, tcut)
        pf = rnd.choice([16, 256, 1024])
        want = sorted({p for p in cuts if p > pos})                        # mlx_batch.want_points: sorted points > pos
        assert chunk_end(pos, L, (pf, C), want) == _lane_old(pos, L, pf, C, want, False)
        assert chunk_end(pos, L, (C,), want) == _lane_old(pos, L, pf, C, want, True)


def test_read_prompt_pieces_marks_and_stop():
    """the one prompt loop: forwards follow the plan, a mark read past splits the hand-over (not the forward), stop is asked between forwards only"""
    from kyojin_core.engine.chunk import read_prompt
    ran, got = [], []

    def forward(a, end):
        ran.append((a, end))
        return end
    fed = lambda o, a, b, done: got.append((o, a, b, done))  # noqa: E731
    assert read_prompt(10, 2, lambda a: min(10, a + 4), forward, fed, marks=[3, 5, 6]) == (10, 10)
    assert ran == [(2, 6), (6, 10)]
    assert got == [(6, 2, 2, 3), (6, 2, 3, 5), (6, 2, 5, 6), (10, 6, 6, 10)]
    ran.clear()
    assert read_prompt(10, 0, lambda a: min(10, a + 4), forward, fed, stop=lambda: len(ran) == 2) == (8, 8)
    assert read_prompt(4, 0, lambda a: 4, forward, fed, stop=lambda: True) == (4, 4)      # the whole prompt is read: nothing left to stop
    assert read_prompt(4, 4, None, forward, fed) == (None, 4)


def test_a_half_read_state_passes_over_the_ends_its_next_forward_has_to_read_past():
    assert chunk_end(8, 100, (10,), (9, 30), least=4) == 20 and chunk_end(8, 100, (10,), (13, 30), least=4) == 13 and chunk_end(8, 100, (4,), (), least=4) == 16
    assert chunk_end(8, 100, step=2, least=4) == 13 and chunk_end(8, 10, (10,), least=4) == 10
    for pos in range(0, 40):
        for least in (0, 3, 9):
            end = chunk_end(pos, 200, (16,), (5, 21, 22, 50), step=7, least=least)
            assert end - pos > least
