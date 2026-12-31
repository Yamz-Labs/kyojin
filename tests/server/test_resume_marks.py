# SPDX-License-Identifier: MIT
"""Resume marks (engine/sched.resume_points, lane_ops.mark_resume): wanted 4096 x 2^i tokens before the end of a prompt, taken where a
prefill pass ends anyway -- never a split of their own."""
from types import SimpleNamespace

import pytest

from kyojin_core.engine import sched
from kyojin_core.engine.chunk import chunk_end
from kyojin_core.engine.lane_ops import mark_resume

K = 1024


def test_wanted_positions_are_4k_to_128k_before_the_end():
    n = 200 * K
    assert sched.resume_points(n) == [n - (4 * K << i) for i in range(5, -1, -1)]
    assert sched.resume_points(24 * K) == [8 * K, 16 * K, 20 * K]
    assert sched.resume_points(24 * K, cached=10 * K) == [16 * K, 20 * K]      # the reused prefix is not read
    assert sched.resume_points(4 * K) == []


def test_a_cut_just_after_a_wanted_position_already_serves_it():
    assert sched.resume_points(8000, cuts=(4096, 7990)) == []                  # 3904 wanted, the cut at 4096 ends a pass 192 rows later
    assert sched.resume_points(8000, cuts=(7990,)) == [3904]                   # a cut far after it does not: an edit in between would miss it


def test_they_are_not_cuts():
    ids = list(range(8 * K))
    assert not set(sched.resume_points(len(ids))) & set(sched.default_cuts(ids, (), grid=0))
    assert sched.default_cuts(ids, (100,)) == (100,)


def read(n, step, cuts=(), needs=True):
    """the passes a prompt of n tokens is read in, `step` rows at most, split at `cuts`, and the resume marks taken"""
    taken, passes = [], []
    store = SimpleNamespace(mark=lambda ln, at, hn, lead: taken.append((at, lead)))
    host = SimpleNamespace(lane_store_for=lambda ln: store, _pc_needs_snapshot=lambda: needs)
    ln = SimpleNamespace(off=0, s=SimpleNamespace(ids=range(n), cuts=cuts), resume=sched.resume_points(n, cuts=cuts))
    while ln.off < n:
        end = chunk_end(ln.off, n, cuts=(next((c for c in cuts if c > ln.off), 0),), step=step)
        passes.append(end - ln.off)
        ln.off = end
        mark_resume(host, ln)
    return passes, taken


def test_an_8k_prompt_read_in_one_pass_has_no_extra_split_and_no_mark():
    passes, taken = read(8 * K, 8 * K)
    assert passes == [8 * K] and taken == []


@pytest.mark.parametrize("n", [128 * K, 400 * K])
def test_a_long_prompt_is_marked_near_its_end_with_the_passes_unchanged(n):
    step = 4096 + 512                                                  # passes off the 4K grid
    passes, taken = read(n, step)
    bare = read(n, step, needs=False)[0]
    assert passes == bare and sum(passes) == n                         # the same passes with and without marks
    ends = {sum(passes[:i + 1]) for i in range(len(passes))}
    for want in sched.resume_points(n):
        first = min(e for e in ends if e >= want)
        assert first == n or (first, True) in taken
    assert taken and all(at in ends and lead for at, lead in taken) and taken[-1][0] >= n - 4 * K - step
    assert len(taken) <= len(sched.RESUME_BACK)


def test_no_mark_on_a_state_that_rewinds_or_on_a_cut():
    assert read(128 * K, 4 * K, needs=False)[1] == []
    n = 64 * K
    _, taken = read(n, 4 * K, cuts=(n - 4 * K,))
    assert n - 4 * K not in [at for at, _ in taken]


def test_the_engine_takes_them_while_it_reads(monkeypatch):
    """BatchGraphEngine over a toy pool: a long prompt leaves marks at pass ends, the passes are those of a run without them"""
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_batch_engine import BPool
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PREFILL_BUDGET", "1024")

    def run(needs):
        marks = []
        e = BatchGraphEngine(BPool(2), ctx=40_000, slots=2, log=lambda *a: None)
        e.pool.max_ctx = 40_000
        e._pc_needs_snapshot = lambda: needs
        e._mark = lambda sid, s, n=None, hn_last=None, lead=False: marks.append((n, lead))
        reads = []
        for name in ("_tick_prefill", "_run_packed"):
            def wrap(*a, _f=getattr(e, name), **k):
                out = _f(*a, **k)
                reads.append(sum(ln.off for ln in e.act.values()))
                return out
            setattr(e, name, wrap)
        h = e.submit([3 + i % 90 for i in range(20_000)], max_new=2, cuts=(19_999,))
        e.start()
        try:
            while True:
                ev = h.events.get(timeout=60)
                if ev[0] == "done":
                    assert ev[1] != "error", ev
                    break
        finally:
            e.stop()
        return reads, marks

    reads, marks = run(True)
    plain_reads, plain = run(False)
    assert reads == plain_reads
    wanted = sched.resume_points(20_000, cuts=(19_999,))
    extra = sorted(set(marks) - set(plain))
    assert extra and all(lead for _, lead in extra) and len(extra) <= len(wanted)
    assert all(any(w <= n < w + 8 * K for w in wanted) for n, _ in extra)
