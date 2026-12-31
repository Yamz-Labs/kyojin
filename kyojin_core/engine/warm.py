"""The one warm-up plan of the serving engines: the warm prompt cycled to a length, the long position touched once at start-up, and the start-up
sequence of an engine that drives steppers (StepperWarmMixin: needs runtime_key, st, ctx, warm_ids, drafter, spec_depth, pick, log, _reset(),
_step_rows(toks, **kw), _join_rows(tap rows of several pieces); lane_rounds takes the backend's K-lane step and verify)."""

import time

from kyojin_core._env import spec_env_on
from kyojin_core.engine import warmup
from kyojin_core.engine.graph_decode_ops import bound
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.spec.arm import is_copy_only
from kyojin_core.spec.batch_runner import time_rounds
from kyojin_core.spec.lane_rounds import propose_all
from kyojin_core.spec.state_iface import head_pick

LONG_ROWS, TAIL_ROWS = 2560, 6           # long warm prompt; the short tail piece of a prefix-hit request
ROUNDS_S = 3.5                           # past this many seconds the warm speculative rounds only run what a request opens with ...
# rows of a short prompt and of its closing piece: one per row tier of the few-row kernels (8 rows up to 40), one up to 64, one between a short and a long prompt
SHORT = ((12, 4), (24, 4), (32, 5), (40, 5), (56, 8), (160, 8))
WAVE_STEPS, WAVE_S = 10, 0.6             # plain K-lane steps: past the ones a wave runs before its step is compiled, while they stay cheap
BUCKETS_S, BUCKETS_MIN = 0.8, 2          # ... and the longer contexts' programs no new live bucket, after the nearest ones
WIDE_S = 2.0                             # a full prompt piece runs its first layers for this many seconds at most: 0.1-0.3 s, over 1 s when no program is in the OS cache
LANE_ROWS, LONG_PIECE, LONG = 512, 128, -1   # warm lanes start again past this many rows (one live bucket); rows per piece of the long first lane; its item in lane_rounds
OPENING = 3                              # verify widths and head backlogs a request opens with: built whatever the time (a cold shader cache needs it most)

BURST_LANES, BURST_ROWS, BURST_ROUNDS, BURST_S = 8, 96, 4, 4.0      # the warm wave of a lane pool: lanes, prompt rows of each, plain rounds per row bucket (warm, warm, capture, replay), seconds at most
GAP_NEW = 24                                                          # tokens of each lane of a gap burst: GAP_ROUNDS with drafters, as many without, and the captures


def cycle(ids, n: int) -> list:
    return (list(ids) * (n // max(1, len(ids)) + 1))[:n]


def long_prompt(ids, ctx: int, rows: int = LONG_ROWS) -> list:
    """`rows` rows of the cycled warm prompt within ctx - 64; [] when it would be a short one (<= 64 rows: nothing new to trace)"""
    n = min(int(rows), max(16, int(ctx) - 64))
    return cycle(ids, n) if n > 64 and len(ids) else []


def wave_plan(ids, k: int, ctx: int) -> list:
    """[(tokens to generate, prompt)] of a warm wave of k lanes: prompts that share no start (one conversation each), and half of the lanes left leave every
    BURST_ROUNDS rounds, so each row bucket (k, .., 4, 2, 1) runs that many"""
    ids = list(ids)
    n, halves = max(1, min(BURST_ROWS, int(ctx) // 4)), (k - 1).bit_length()
    return [(BURST_ROUNDS * (1 + halves - i.bit_length()), cycle(ids[i % len(ids):] + ids[:i % len(ids)], n)) for i in range(k)]


def gap_plan(ids, n: int, ctx: int) -> list:
    """[(tokens to generate, prompt)] of n lanes that stay together: the plain rounds a gap is read from, with their drafters and then without"""
    ids = list(ids)
    rows = max(1, min(BURST_ROWS, int(ctx) // 4))
    return [(GAP_NEW, cycle(ids[i % len(ids):] + ids[:i % len(ids)], rows)) for i in range(n)]


def measure_plan(ids, ctx: int, least: int) -> list:
    """the requests before the warm wave, in two steps: two prompts of `least` rows (sched.pc_min: a shorter one is not reused; two: a lone request is not a lane of
    the pool); then both again, longer by BURST_ROWS rows. The new rows are read on the kept sessions, whose KV is allocated: a prompt pass that
    allocates nothing, the only kind whose memory peak is the pass's own (tick.step_peak). Without it no pass was measured in the wave (each one opens a
    session) and the prompts of the first bursts were admitted one per pass (kv_budget.admit_unmeasured)"""
    ids, n = list(ids), max(BURST_ROWS, int(least))
    if n + BURST_ROWS > int(ctx) // 4:
        return []
    two = ids, ids[1:] + ids[:1]
    new = 2 * BURST_ROUNDS                                             # the first is still decoding when the second is read: a mixed pass
    return [[(new, cycle(p, n)) for p in two], [(new, cycle(p, n + BURST_ROWS)) for p in two]]


def lane_plan(k: int, depth: int) -> tuple:
    """-> (before the port opens, after): the (lanes, rows) items of lane_rounds for a pool of k lanes whose rounds draft `depth` tokens (0 = plain), 1 row =
    the plain step. Before: what a burst runs as its users leave: every lane count of the plain step (left for later they cost the first burst 2 to 13 %),
    or the full wave's rounds when the lanes speculate (the smaller ones: no loss). After: the smaller waves, then the shorter drafts."""
    less = range(k - 1, 1, -1)
    if depth <= 0:
        return [(k, 1)] + [(n, 1) for n in less], []
    full = (1, depth + 1)
    return [(k, r) for r in full], [(n, r) for r in full for n in less] + [(n, r) for r in range(depth, 1, -1) for n in range(k, 1, -1)]


def lane_draft(sts, ids, taps: list, toks: list, depth: int, join) -> None:
    """the draft pass of a speculative lane round, as a wave runs it, on the taps each lane kept of its warm prompt `ids`: a verify alone left
    the first served round the draft head's programs for this many lanes. A lane without a tap drafter or without taps: nothing to build."""
    drs = [getattr(st, "drafter", None) for st in sts]
    if depth <= 0 or not all(dr is not None and dr.needs_taps and rows for dr, rows in zip(drs, taps)):
        return
    try:
        for dr, rows, t in zip(drs, taps, toks):
            r = rows[0] if len(rows) == 1 else join(rows)
            dr.reset(ids)
            dr.feed(r, len(ids) - int(r.shape[0]))
            dr.push([t])
        propose_all(drs, [depth] * len(drs))
    finally:
        for dr in drs:
            dr.reset([])


def lane_rounds(sts, ids, todo: list, long_ids=None, *, pick, step, verify, traces, fresh, plain, spec, draft=None):
    """run the (lanes, rows) items of `todo`, each taken off the list once done, and yield after every piece: a lane's prompt, one round. A lane reads the
    short prompt `ids` first. 1 row: step(sts, toks) until its program was traced (traces() counts them) and ran once more, WAVE_STEPS at most; a lane that
    speculates runs it as it does in a wave, its drafter off (plain / spec). More rows: draft(sts, ids, taps, toks, depth) when given (lane_draft),
    then one verify(sts, rows). LONG: the first lane reads long_ids by pieces
    and a short tail (the first-seen shapes of a prefix-hit joiner: a long position, sparse / compressed attention paths), then the full wave steps twice."""
    toks, taps = [], []

    def read(st, ids):
        lg = st.prefill(ids)
        return int(pick(lg[0] if isinstance(lg, tuple) else lg))

    def steps(k, most):
        t0, seen = time.time(), False
        for st in sts[:k]:
            plain(st)
        try:
            for i in range(most):
                if i >= 2 and not seen and time.time() - t0 > WAVE_S:
                    break
                n0 = traces()
                with head_pick():                                   # the program of a greedy wave
                    am, _lg = step(sts[:k], toks[:k])
                toks[:k] = [int(x) for x in am.tolist()]
                yield
                if seen:
                    break
                seen = traces() > n0
        finally:
            for st in sts[:k]:
                spec(st)
    while todo:
        k, rows = todo[0]
        if toks and max(st.n for st in sts) > LANE_ROWS:
            for st in sts:
                fresh(st)
            toks.clear()
            taps.clear()
        while len(toks) < k:
            st = sts[len(toks)]
            toks.append(read(st, ids))
            taps.append(list(getattr(st, "aux_rows", None) or ()))        # the drafter's taps of the warm prompt (none: no drafter)
            yield
        if rows == LONG:
            for i in range(0, len(long_ids), LONG_PIECE):
                sts[0].prefill(long_ids[i:i + LONG_PIECE])
                yield
            toks[0] = read(sts[0], long_ids[:TAIL_ROWS])
            yield from steps(k, 2)
        elif rows == 1:
            yield from steps(k, WAVE_STEPS)
        else:                                                      # DS4.1 K=2 x 4 rows: 2.4 s at the first round
            if draft is not None:
                draft(sts[:k], ids, taps[:k], toks[:k], rows - 1)
                yield                                              # a piece of its own: the first one builds the head's pass
            am, _lg = verify(sts[:k], [[t] * rows for t in toks[:k]])
            toks[:k] = [int(a[-1]) for a in am]
            yield
        todo.pop(0)


class StepperWarmMixin:
    """The one-lane start-up sequence of a stepper engine."""
    idle_warm = None

    def _after_port(self, name: str, make) -> None:
        """the pieces of make() run while the opened server is idle; an engine without a serving loop runs them now"""
        if self.idle_warm is not None:
            self.idle_warm.add(name, make)
            return
        for _ in make():
            pass

    def _drafts(self) -> bool:
        """requests speculate. A drafter that is bound but switched off stays cold: turning it on warms the engine again (_rebuild_for_flags)"""
        return self.drafter is not None and self.spec_depth > 0 and spec_env_on()

    def _plain_token(self, t: int) -> None:
        """one token as a lone lane that does not speculate decodes it: its pipelined launch (see the lane store), else the plain step"""
        st = self.st
        launch = st.launch_argmax if st.pipeline_ok() else st.launch_plain if st.aux and st.pipeline_rows_ok() else None
        if launch is None:
            st.step_argmax([t], taps=False)
        else:
            launch(t).item()

    def warm_sequence(self):
        """trace the T = 1 decode step and touch the prefill before the first request (Engine.warmup: the heartbeat)"""
        t0 = time.time()
        for n, tail in SHORT if self.warm_ids else ():
            if n + tail < int(self.ctx) and not 64 < n <= 64 + len(self.warm_ids):       # a long enough warm prompt is the one between short and long
                self._reset()
                self.st.prefill(cycle(self.warm_ids, n))
                self.st.prefill(cycle(self.warm_ids, tail))
        self._reset()
        w_ids = list(self.warm_ids) if len(self.warm_ids) >= 16 else cycle(self.warm_ids, 16)
        lg = self.st.prefill(w_ids)
        ar = self.st.aux_rows
        warm_taps = None
        if ar:
            warm_taps = self._join_rows(ar)
        t = self._warm_steps(lg)
        # Pre-warm multi-row verify kernels (T=2..spec_depth+1) and compiled drafter regions before serving
        dr = self.drafter
        if not long_prompt(self.warm_ids, *self._long_plan()):   # else _read_long runs whole rounds of every width
            self._warm_verify(t)
        dr = dr if self._drafts() else None
        head = dr.head if dr is not None else None
        if head is not None and head._c_draft is not None and head.window > 0:
            head.warm(max(1, len(self.st.aux)), self.spec_depth or 1)
        elif dr is not None and self.spec_depth > 0 and dr.needs_taps and warm_taps is not None and int(warm_taps.shape[0]) >= 2:
            dr.reset(w_ids[:2])
            dr.feed(warm_taps[:2], 0)
            dr.push([t])
            dr.propose(min(self.spec_depth, 2))
            dr.reset([])
        self._warm_tq_variants()
        self._warm_wide()
        self._warm_long()
        self._warm_caps()
        self.log(f"{self.runtime_key} engine warm-up {time.time() - t0:.1f}s")

    def _warm_wide(self) -> None:
        """the programs only a full prompt piece takes (gathered keys, tiles of many rows per expert, products by width), built on its first layers: one step
        of every kind, WIDE_S at most, on rows spread over the vocabulary (a repeated prompt sends them all to a few experts). Left to the first long
        prompt they were 0.25-0.85 s of an idle GPU (8192 rows: 4678 tok/s, the next ones 6948). A warm-up extra: it never stops the server."""
        st, t0 = self.st, time.time()
        rows = min(int(getattr(st, "chunk", 0) or 0), int(self.ctx) - 64)
        if (fit := getattr(getattr(self, "memory", None), "piece_rows", None)) is not None:   # no wider piece than a prompt will be read in
            rows = fit(rows)
        if rows <= LONG_ROWS or not self.warm_ids:                 # the long warm prompt holds a piece this wide
            return
        n = [0]

        def after(outs):
            n[0] += 1
            st.o.eval(*outs)
            return time.time() - t0 < WIDE_S
        try:
            self._reset()
            ids = self.meta.probe_ids(self._probe_cfg, rows)
            with bound(getattr(st.ex, "be", None), _host_tokens=ids):
                st._set_live(rows)
                st.ex.run(tokens=st.o.int32(ids), pos=st.o.span(0, rows), head_rows="last", _opening=after)
            self.log(f"{self.runtime_key} engine: first {n[0]} steps of a {rows}-row prompt piece {time.time() - t0:.1f}s")
        except Exception as exc:                                   # noqa: BLE001
            self.log(f"{self.runtime_key} engine: wide warm-up skipped: {type(exc).__name__}: {str(exc)[:160]}")
        finally:
            self._reset()

    def _read_long(self, long_ids):
        """the long prompt, a short tail piece, then what a request runs from that position: the plain step, or the rounds of a speculative one"""
        self._reset()
        st = self.st
        st.prefill(long_ids)
        taps = [(self._join_rows(st.aux_rows), st.n)] if st.aux_rows else []
        lg = st.prefill(long_ids[:TAIL_ROWS])                    # the short tail piece of a prefix-hit request
        if st.aux_rows:
            taps.append((self._join_rows(st.aux_rows), st.n))
        if not self._drafts() or not self._warm_rounds(list(long_ids) + list(long_ids[:TAIL_ROWS]), taps):
            t = self._warm_steps(lg)
            self._warm_verify(t)
            for _ in range(2):
                self._plain_token(t)
        self._warm_buckets(len(long_ids) + TAIL_ROWS)

    def _warm_rounds(self, ids, taps) -> bool:
        """the rounds of a speculative request, as it runs them, from the end of `ids`: the head reads the prompt's taps, then draft + verify + commit at
        every width (twice: the first builds, the second is the price the controller starts from), the head's catch-up pieces, the pipelined plain
        programs. A verify alone left the first request the head's fills per row count, the one-row programs and a cost table without a price.
        False: this drafter cannot be run here"""
        dr, st, t0 = self.drafter, self.st, time.time()
        if dr.needs_taps:
            if not taps:
                return False
            for rows, end in taps:
                self._append_taps(rows, end - int(rows.shape[0]))
            self._draft_ingest(dr, ids)
        else:
            dr.reset(ids)
        self.fed = list(ids)
        dr.push(ids[:1])
        ctl = self._spec_policy(None)

        def draft(k):
            if ctl is None or is_copy_only(dr):                  # a copy drafter has no head to run: only the verify widths are built
                return dr.propose(k)
            d, _ = dr.propose_conf(min(k, max(1, int(ctl.s1))))
            if d and len(d) < k:
                dr.extend_conf(k - len(d))
        ver = self._verifier(on_taps=(lambda i, rows, n0: dr.feed(rows) if rows is not None else None) if dr.needs_taps else None, count=None)
        rt, cost, text = get_runtime(self.runtime_key), {}, list(self.warm_ids)
        late = lambda: time.time() - t0 > ROUNDS_S  # noqa: E731

        def rounds(widths):
            for T in widths:
                elapsed = time.time() - t0
                if T > OPENING and elapsed > ROUNDS_S:
                    break
                reps = 3 if elapsed <= ROUNDS_S * 0.5 else 1             # median of 3 while within budget; drop to 1 so wide kernels still compile & seed
                got = time_rounds(lambda: ver, [T], text[T:] + text[:T], rt.synchronize, time.perf_counter, draft=draft, after=dr.push, reps=reps)
                cost[T] = got[T][0]
        last = int(self.spec_depth) + 1
        rounds(range(1, min(OPENING, last) + 1))                       # a big trunk runs out of time: first what every request opens with, the wide rows last
        draft(1)                                                 # takes the last round's rows: the pieces below are exact
        for i, r in enumerate((0, *dr.catch_up_rows) if taps else ()):       # 0: the last pair alone, what a round with nothing accepted leaves
            if i >= OPENING and late() or r >= int(taps[0][0].shape[0]):
                break
            dr.feed(taps[0][0][:r + 1])
            dr.push(cycle(text, r + 1))
            draft(1)
        rounds(range(OPENING + 1, last + 1))
        self.spec_cost.seed(cost)
        if st.plain_run_ok():
            for launch in (st.launch_rows1, st.launch_plain):
                x = text[0]
                for _ in range(2):
                    x = launch(x)
                    x = x[0] if isinstance(x, tuple) else x
                x.item()
        dr.reset([])
        return True

    def _warm_buckets(self, n: int) -> None:
        """a compiled step is one program per live bucket: the ones a greedy request opens with, traced for the buckets past row `n`, nearest first
        (25-70 ms of host each, 4 of them on the first request of every bucket). The BUCKETS_MIN nearest now, the others in the idle time."""
        if not getattr(self.st, "compile", False):
            return
        from kyojin_core.engine.scheduler import live_bucket, live_buckets
        self._reset()
        far = [b for b in live_buckets(int(self.plan_ctx)) if b > live_bucket(n, 4)]
        rest, far = far[BUCKETS_MIN:], far[:BUCKETS_MIN]
        for _ in self._bucket_pieces(far):
            pass
        if rest:
            self._after_port("live buckets", lambda: self._bucket_pieces(rest, BUCKETS_S))

    def _warm_caps(self) -> None:
        """a growing KV buffer has its own steps below the first live bucket, and every step is a new program of every row count (30-50 ms of host each,
        in the middle of a request). Every width of a round at every step: the smallest step now (a request opens there), the others in the idle time."""
        st = self.st
        if not (getattr(st, "compile", False) and self.warm_ids):
            return
        from kyojin_core.engine.scheduler import LIVE_MIN
        self._reset()
        st._set_live(1)
        if not st._capsig():                                       # no growing buffer: one capacity, warmed above
            return
        ctx = int(self.ctx)                                        # a mark is a row position: past ctx the step writes outside the state (mx.cpu: a crash)
        caps = [min(st.o.cap_bucket(1), ctx)]
        while caps[-1] < min(LIVE_MIN, ctx):
            caps.append(min(st.o.cap_bucket(caps[-1] + 1), ctx))
        widths = range(1, int(self.spec_depth) + 2) if self._drafts() else ()
        first, rest = caps[:1], caps[1:]
        for _ in self._bucket_pieces(first, widths=widths):
            pass
        if rest:
            self._after_port("kv capacities", lambda: self._bucket_pieces(rest, widths=widths))

    def _bucket_pieces(self, todo: list, most_s: float | None = None, widths=None):
        """one piece per program of the row marks `todo` (live buckets, KV capacity steps), each taken off the list once built, most_s seconds of them at most.
        widths: the verify widths (None = the ones a request opens with). The rows read are whatever
        the state holds: only the programs matter, the state is reset after. A program that cannot be built at a jumped position is left to the request, and
        so are all of them once the engine's own state holds a conversation."""
        st, t, spent = self.st, int(self.warm_ids[0]), 0.0
        if getattr(self, "fed", None):
            todo.clear()
            return
        runs, pinned = [(1, lambda: self._plain_token(t))], set(st._eager_progs)
        if self._drafts():
            widths = (2, 3)[:int(self.spec_depth)] if widths is None else widths
            runs = [(T, lambda T=T: self._step_rows([t] * T, return_argmax=True)) for T in widths]
            if st.plain_run_ok():
                runs += [(1, lambda: st.launch_rows1(t)[0].item()), (1, lambda: st.launch_plain(t).item())]
        try:
            while todo and (most_s is None or spent < most_s):
                st.n = todo[0] - 8
                for T, run in runs:
                    if st.n + T > todo[0]:                        # every call stays under the mark: each one moves st.n
                        st.n = todo[0] - max(8, T)
                    t0 = time.time()
                    run()
                    spent += time.time() - t0
                    yield
                todo.pop(0)
        finally:
            if st._eager_progs - pinned:
                st._eager_progs.intersection_update(pinned)
            self._reset()

    def _warm_steps(self, lg) -> int:
        t = self.pick(lg[0] if isinstance(lg, tuple) else lg)
        for _ in range(2):
            out = self.st.step([t])
            t = self.pick(out[0] if isinstance(out, tuple) else out)
        return t

    def _warm_verify(self, t) -> None:
        if self._drafts():
            for k_rows in range(2, self.spec_depth + 2):
                self._step_rows([t] * k_rows, return_argmax=True)

    def _warm_tq_variants(self):
        """a TQ KV store compiles one kernel per (rows, key splits, ...): the splits follow the live bucket, so the first step of a context that crosses
        into a new bucket class (or the first verify width at a depth) paid 200-370 ms on a client request, spiking the spec controller's cost table and
        switching the drafter off for the request (q27 tq4: 13 of 24 rounds, fp16 0 of 209). Here every bucket up to the capacity takes one step of every
        width 1..depth+1 at its position (the rows read are whatever the empty state holds: only the compiled variants matter), then the state is reset."""
        stores = [v for v in (self.st.ex.state or {}).values() if getattr(v, "fixed", False) and "kbits" in getattr(v, "cfg", {})]  # duck: per-kind state objects, only a fixed TQ KV store carries `fixed` + cfg["kbits"]
        if not stores:
            return
        t0 = time.time()
        from kyojin_core.engine.scheduler import live_buckets
        cap = min(int(getattr(v, "maxcap", None) or v.cap) for v in stores)      # the configured rows: `cap` is what the buffers hold now
        if getattr(self, "_plan_ctx", 0):                                        # a raised ceiling widened them: warm what was planned
            cap = min(cap, self._state_cap)
        widths = range(1, max(int(self.spec_depth or 0), 0) + 2)
        t = int(self.warm_ids[0]) if self.warm_ids else 0
        n_steps = 0
        try:
            for b in live_buckets(cap):
                for T in widths:
                    self.st.n = max(b - T, 0)
                    if T > 1:
                        self._step_rows([t] * T, return_argmax=True)
                    else:
                        self.st.step([t])
                    n_steps += 1
        finally:
            self._reset()
        self.log(f"{self.runtime_key} engine tq warm-up: {n_steps} steps over {len(list(live_buckets(cap)))} live buckets {time.time() - t0:.1f}s")
