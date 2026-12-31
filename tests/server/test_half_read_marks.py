"""Prompt points kept while the decoder half of a prompt read is left out (Stepper.half_read, engine/ced.py): the engine may only go on from such a point with more
rows than the tail. A fake stepper that refuses anything else, on the real MlxEngine: alone, in a wave, over RAM snapshots, kept points and shared passes. No model, no GPU."""
import random

import pytest

pytest.importorskip("mlx.core")

from tests.server.test_mlx_batch_4u import C, G, Lane, drain, eng4, model, ref  # noqa: E402,F401
from kyojin_core.server import mlx_engine as ME  # noqa: E402

TAIL = 8


class HalfLane(Lane):
    """`lost`: the last forward left the decoder half out; the next one has to rewrite it (more rows than TAIL)"""
    half_ok, half_tail = True, TAIL
    halves = 0

    def rebuild(self):
        return HalfLane()

    def snapshot(self):
        return (list(self.hist), self.n, (), ()) + ((self.half_read,) if self.half_read else ())

    def restore(self, snap):
        super().restore(snap)
        self.half_read = snap[4] if len(snap) > 4 else 0

    def prefill(self, ids, follow=0):
        assert not self.half_read or len(ids) > TAIL, f"{len(ids)} rows on a half read state"
        out = super().prefill(ids)
        self.half_read = TAIL if len(ids) > TAIL and follow > TAIL else 0
        HalfLane.halves += bool(self.half_read)
        return None if self.half_read else out

    def step(self, ids):
        assert not self.half_read, "a token decoded on a half read state"
        return super().step(ids)


@pytest.fixture
def engine(eng4, monkeypatch):  # noqa: F811
    monkeypatch.setattr("tests.server.test_mlx_batch_4u.Lane", HalfLane)
    HalfLane.halves = 0
    return eng4


def test_the_last_grid_points_of_a_lone_prompt_are_half_read_and_serve_the_next_one(engine):
    eng, st = engine(budget=8)
    doc = [5 + (i * 37) % 80 for i in range(5 * C + 20)]
    assert drain(eng.submit(doc, max_new=3))[0] == ref(doc, 3)
    assert HalfLane.halves == 5                                         # every chunk but the last
    other = doc[:4 * C + 5] + [3] * 40                                  # leaves the document after its fourth chunk
    out = drain(eng.submit(other, max_new=3))
    assert out[0] == ref(other, 3) and out[2]["cached_tokens"] == 4 * C
    near = doc[:4 * C + 2] + [4]                                        # 3 rows past that point, fewer than the tail: from an earlier one
    out = drain(eng.submit(near, max_new=3))
    assert out[0] == ref(near, 3) and 0 < out[2]["cached_tokens"] <= 3 * C


@pytest.mark.parametrize("seed", range(16))
def test_no_forward_the_tail_covers_ever_starts_from_a_half_read_point(engine, seed):
    rng = random.Random(seed)
    eng, st = engine(budget=rng.choice([2, 6, 30]), pf_full=rng.random() < .5)
    talks = [[5 + rng.randrange(80) for _ in range(rng.randrange(10, 6 * C))] for _ in range(3)]
    for _ in range(12):
        wave = []
        for _ in range(rng.choice([1, 1, 2, 4])):
            i = rng.randrange(len(talks))
            near = rng.randrange(len(talks[i]) // G + 1) * G + rng.randrange(4)                # just past a point the talk's first prompt may have left
            ids = talks[i][:near] if rng.random() < .6 else list(talks[i])
            ids += [5 + rng.randrange(80) for _ in range(rng.choice([1, 3, TAIL, TAIL + 1, 30, 2 * C]))]
            cuts = tuple(sorted(rng.sample(range(1, len(ids)), min(len(ids) - 1, rng.choice([0, 1, 2])))))
            wave.append((i, ids, eng.submit(ids, max_new=rng.choice([1, 4]), **({"cuts": cuts} if cuts else {}))))
        for i, ids, h in wave:
            toks, reason, _ = drain(h)
            assert reason == "length" and toks == ref(ids, len(toks)), (reason, len(ids))
            if len(ids) < 12 * C:
                talks[i] = ids + toks
    assert HalfLane.halves > 0
