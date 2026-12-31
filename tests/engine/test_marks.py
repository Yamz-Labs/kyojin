import random

from kyojin_core.engine.marks import end_mark, read_marks
from kyojin_core.engine.sched import turn_cut


def _legacy_solo(n, start, C, n_snaps, cuts):
    """the inline policy MlxEngine._feed_prompt used before marks.py"""
    last = ((n - 1) // C) * C
    keep = {last - j * C for j in range(min(n_snaps, 3)) if last - j * C > 0}
    tcut = turn_cut(cuts, start, n)
    if tcut in keep:
        tcut = 0
    return sorted({p for p in keep if start < p < n} | ({tcut} - {0}))


def test_lone_set_equals_legacy_solo():
    rnd = random.Random(7)
    for _ in range(400):
        C = rnd.choice([64, 128, 256])
        n = rnd.randint(2, C * 6)
        start = rnd.choice([0, 0, rnd.randint(0, n - 1)])
        cuts = tuple(rnd.randint(1, n - 1) for _ in range(rnd.randint(0, 3)))
        ns = rnd.randint(0, 5)
        keep, tcut = read_marks(n, start, C, ns, cuts)
        assert sorted({p for p in keep if p > start} | ({tcut} - {0})) == _legacy_solo(n, start, C, ns, cuts)


def test_end_mark():
    assert end_mark(100, [], 1, True) == "logits"
    assert end_mark(100, [], 4, True) == "snap"
    assert end_mark(100, [64], 4, True) == ""
    assert end_mark(100, [100], 1, True) == ""
    assert end_mark(100, [], 1, False) == ""
