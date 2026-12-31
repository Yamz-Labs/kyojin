"""engine/warm.py: the one warm-up plan (prompt cycling, long position) shared by the mlx and graph serving engines."""
from kyojin_core.engine import warm as W


def test_cycle_and_long_prompt():
    assert W.cycle([1, 2, 3], 7) == [1, 2, 3, 1, 2, 3, 1] and W.cycle([1, 2, 3], 2) == [1, 2]
    assert W.long_prompt([5, 6], 1 << 20) == W.cycle([5, 6], W.LONG_ROWS)            # capped at LONG_ROWS
    assert len(W.long_prompt([5, 6], 1000)) == 936                                    # fits ctx - 64
    assert W.long_prompt([5, 6], 100) == [] and W.long_prompt([], 4096) == []         # nothing new to trace / nothing to cycle


class Lane:
    def __init__(self, log): self.n, self.log = 0, log
    def prefill(self, ids): self.n += len(ids); self.log.append(("read", len(ids))); return 1


def lanes(log, todo, long_ids=None, trace_at=3):
    """lane_rounds over three fake lanes whose plain step of a new lane count is traced at its `trace_at`-th run"""
    import numpy as np
    runs = {}

    def step(sts, toks):
        runs[len(sts)] = runs.get(len(sts), 0) + 1
        log.append(("step", len(sts), max(s.n for s in sts)))
        return np.array(toks), None

    def verify(sts, rows):
        log.append(("verify", len(sts), len(rows[0])))
        return [np.array(r) for r in rows], None
    return W.lane_rounds([Lane(log) for _ in range(3)], [1] * 16, todo, long_ids, pick=int, step=step, verify=verify,
                         traces=lambda: sum(n >= trace_at for n in runs.values()), fresh=lambda st: setattr(st, "n", 0),
                         plain=lambda st: log.append("plain"), spec=lambda st: log.append("spec"))


def test_the_port_waits_for_what_a_burst_opens_with():
    first, rest = W.lane_plan(4, 2)
    assert first == [(4, 1), (4, 3)] and rest[:4] == [(3, 1), (2, 1), (3, 3), (2, 3)] and rest[4:] == [(4, 2), (3, 2), (2, 2)]
    assert W.lane_plan(3, 0) == ([(3, 1), (2, 1)], [])


def test_a_plain_step_runs_until_its_program_ran_again():
    log = []
    list(lanes(log, [(3, 1), (2, 1), (3, 3)]))
    assert log.count(("step", 3, 16)) == log.count(("step", 2, 16)) == 4 and log[-1] == ("verify", 3, 3)
    log = []
    list(lanes(log, [(3, 1)], trace_at=99))
    assert log.count(("step", 3, 16)) == W.WAVE_STEPS                                     # nothing compiles


def test_a_closed_wave_goes_on_where_it_was():
    """a request arrives inside the plain rounds: the lanes speculate again, the item stays on the list"""
    log, todo = [], [(3, 1), (2, 1)]
    it = lanes(log, todo)
    for _ in range(4):
        next(it)
    it.close()
    assert log.count("spec") == log.count("plain") == 3 and todo == [(3, 1), (2, 1)]
    list(lanes(log, todo))
    assert not todo


def test_the_long_first_lane_is_read_by_pieces_after_the_short_waves():
    log = []
    n = sum(1 for _ in lanes(log, [(3, 1), (3, W.LONG)], [1] * 700))
    at = log.index(("read", 128))
    assert ("step", 3, 16) in log[:at] and log[at:at + 4] == [("read", 128)] * 4
    assert ("step", 3, 716 + W.TAIL_ROWS) in log and ("read", W.TAIL_ROWS) in log and n >= 3 + 4 + 6 + 2


def test_idle_pieces_stop_for_a_request_and_go_on_after_it():
    import time

    from kyojin_core.engine.warm_idle import QUIET_S, IdleWarm
    said, log, todo = [], [], [1, 2, 3]

    def job():
        log.append("take")
        try:
            while todo:
                log.append(todo.pop(0))
                yield
        finally:
            log.append("back")
    iw = IdleWarm(said.append)
    iw.add("job", job)
    assert not iw.due(9.0)                                                                # the port is closed
    iw.opened = time.perf_counter()
    assert not iw.due(9.0)                                                                # a client that waited for the port comes first
    iw.opened -= QUIET_S
    assert iw.due(9.0)
    iw.step()
    iw.pause(time.perf_counter())
    assert log == ["take", 1, "back"] and not iw.due(0.0) and iw.due(QUIET_S) and iw.wait > 0
    while iw.jobs:
        iw.step()
    assert log == ["take", 1, "back", "take", 2, 3, "back"] and "longest wait of a request" in said[-1]
    iw.add("bad", lambda: iter(()).throw(RuntimeError("boom")))
    iw.step()
    assert not iw.jobs and "bad skipped" in said[-2]


def test_wave_plan_leaves_by_halves_with_prompts_of_their_own():
    from kyojin_core.engine.warm import BURST_ROUNDS, BURST_ROWS, wave_plan
    plan = wave_plan(range(100, 140), 8, 10240)
    new = [n for n, _ in plan]
    assert [sum(n > r * BURST_ROUNDS for n in new) for r in range(4)] == [8, 4, 2, 1]
    assert len({p[0] for _, p in plan}) == 8 and {len(p) for _, p in plan} == {BURST_ROWS}
    assert {len(p) for _, p in wave_plan([1, 2], 4, 128)} == {32}


def test_the_warm_up_constants_are_each_set_once():
    import ast
    import collections
    from kyojin_core.engine import warm
    names = collections.Counter(t.id for n in ast.parse(open(warm.__file__).read()).body if isinstance(n, ast.Assign) for a in n.targets
                                for t in (a.elts if isinstance(a, ast.Tuple) else [a]) if isinstance(t, ast.Name))
    assert [k for k, v in names.items() if v > 1] == []
    assert warm.WAVE_S < 1 < warm.BURST_S


def test_measure_plan_reads_new_rows_on_allocated_sessions():
    """the second step continues both prompts of the first (sessions kept, KV allocated: the reuse floor is reached) by enough rows to be sampled (>= 64)"""
    from kyojin_core.engine.warm import measure_plan
    first, second = measure_plan(range(100, 140), 10240, 256)
    assert len(first) == len(second) == 2 and first[0][1][0] != first[1][1][0]
    for (_, head), (_, longer) in zip(first, second):
        assert len(head) == 256 and longer[:256] == head and len(longer) - 256 >= 64
    assert measure_plan([1, 2], 1024, 256) == []


def test_a_speculative_lane_round_drafts_on_the_warm_taps_before_it_verifies():
    """lane_draft: each drafter reads its lane's taps of the warm prompt and drafts in the head's one pass; it holds nothing after"""
    import numpy as np
    log = []

    class Dr:
        needs_taps = True

        def reset(self, ids): log.append(("reset", len(ids)))
        def feed(self, rows, pos): log.append(("feed", rows.shape[0], pos))
        def push(self, t): log.append(("push", t))

        @classmethod
        def batch_propose(cls, drs, depth):
            log.append(("propose", len(drs), depth))
            return ([[1] * depth for _ in drs],)

    sts = [Lane(log) for _ in range(2)]
    for st in sts:
        st.drafter, st.aux_rows = Dr(), [np.zeros((4, 2)), np.zeros((2, 2))]

    def verify(s, rows):
        log.append(("verify", len(s), len(rows[0])))
        return [np.array(r) for r in rows], None
    list(W.lane_rounds(sts, [1] * 16, [(2, 4)], pick=int, step=None, verify=verify, traces=lambda: 0, fresh=None, plain=None, spec=None,
                       draft=lambda *a: W.lane_draft(*a, join=np.concatenate)))
    assert [e for e in log if e[0] != "read"] == [("reset", 16), ("feed", 6, 10), ("push", [1])] * 2 + [("propose", 2, 3), ("reset", 0), ("reset", 0), ("verify", 2, 4)]
    log.clear()
    sts[1].drafter = None                                                                  # no drafter on a lane: nothing to build
    W.lane_draft(sts, [1] * 16, [st.aux_rows for st in sts], [1, 1], 3, np.concatenate)
    assert not log
