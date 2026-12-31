"""engine.tick: the one engine tick (DIR-1203-7 E2). Every backend's batch step is this loop over the admitted lanes.

A lane (Admission._lanes()) is one request in flight: .s its Session, .nxt the next input token (None while its prompt is fed),
.off the prompt rows fed, .dr its drafter (None = plain), .pick its sampler (None = greedy).

  (a) cancelled lanes leave (Admission._leave(lane, reason));
  (b) prefilling lanes = nxt None, decoding lanes = the rest;
  (c) prefills and a mixed row budget -> prompt slices in bound_cold_prefills order (short continuations first, at most PF_COLD cold
      prompts; each cut at its next split
      point, >= MIN_SLICE rows unless it ends the prompt) packed with the decode rows in ONE forward; the drafter follows each slice from its taps.
      Decoding lanes in drafted rounds that pay (_drafting) keep them: the slices are packed without the decode rows, then (e) runs;
      either way a prompt of several passes (_long_gate) then waits while the decoders take their share of the time in ticks of their own;
  (d) else the lone prefillers (_prefill_lanes: one by default, same order) -> one prompt chunk each;
  (e) decoding lanes -> one speculative round when the backend runs one (spec.round.run_batch), else one plain forward;
  (f) every lane advances by its token: Session.push, next input, drafter push; a finish reason -> leave.

The backend adapter only runs the forwards and keeps its own marks (prefix snapshots, memory and trace accounting):
  _mix_budget() -> rows of a mixed step (0 = no mixed steps)    _mix_rows(dec, budget) -> prompt rows that fit next to the decode rows
  _lone_rows(budget) -> rows of a lone prefill chunk             _lone_chunk(lane, rows) -> its solo-plan rows (default rows)   _next_cut(lane) -> next prompt split point (0 = none)   _feed(s) -> prompt rows
  _forward_mixed(dec, packed) -> (out, toks of dec)              _lane_row(out, lane) -> that lane's last logits row
  _forward_prefill(lane, part, on_chunk) -> last logits row (None: failed, lane ended)       _forward_decode(dec) -> toks of dec
  _prefill_lanes(pres, dec) -> the lone prefillers of this tick (default the first)
  _step_encode() -> an image still in the vision tower goes a step on (default: none does)   _runnable(pres) -> the prompts not held up by it
  _encode_ahead(packed) -> the images of the slices are there before the pass; a lane whose are not leaves `packed`
  _lane_taps(lane) -> drafter taps of the lane's last forward rows     _drafter_lost(lane)    _slice_marks(lane, taps, last)    _mixed_end(dec, packed)
  _spec_round(dec) -> True when a speculative round ran           _spec_drop()           _push(s, tok) -> finish reason or None
  _prompt_behind_step() -> the prompts wait a tick behind a launched step, then share a forward
  _drafting(dec) -> their next round drafts and pays               _wait_prompts() waits for that pass (before a timed round)
"""
from __future__ import annotations

import time

from kyojin_core.graph.token_guard import token_argmax
from kyojin_core.engine.chunk import chunk_end, half_rows
from kyojin_core.engine.lanes import bump_stat, is_oom
from kyojin_core.kv.live import PAST_CTX

MIN_SLICE = 16                                                      # a mixed step always moves the joiner's prompt by at least this many rows
CRAWL_ROWS, CRAWL_SPARE = 128, 256 << 20                            # under the margin: up to this many rows while this much stays free beside them


def step_peak(a0: int, a1: int, growth: float, peak) -> int | None:
    """transient peak bytes of a mixed step (allocated bytes a0 before, a1 after, peak() during it); None = skip the sample: the permanent
    growth exceeds what KV + fresh fixed state explain (table doubling / prefix snapshot copy), so the peak is not the step's transient"""
    if a1 - a0 > (16 << 20) + 2 * growth:
        return None
    return max(0, peak() - max(a0, a1))


def peak_line(peaks: dict, rows: int, peak: int) -> tuple:
    """(bytes per row, base bytes) of the mixed steps measured so far, this one (`rows`, `peak`) included: a line at or above every sample. `peaks`
    keeps the largest peak of each power-of-two row class. The base is what a step costs whatever its rows (a dequantized weight tile): read as a
    per-row cost from a 64-row tail slice it was 16x too high for a full step, and slices shrank to MIN_SLICE with the memory free. Samples of one
    class only: all of it per row."""
    c = int(rows).bit_length()
    if peak >= peaks.get(c, (0, -1))[1]:
        peaks[c] = (int(rows), int(peak))
    (r0, p0), (r1, p1) = peaks[min(peaks)], peaks[max(peaks)]
    if r1 < 2 * r0:
        return max(p / r for r, p in peaks.values()), 0
    per = max(0.0, (p1 - p0) / (r1 - r0))
    return per, max(0, max(p - per * r for r, p in peaks.values()))


def row_cap(rows: int, n_dec: int, row_bytes: float, dev_free: int, margin: int, base: float = 0) -> tuple:
    """(rows, was_capped): a mixed step's prefill rows within the free device memory. The allocator's cache does not count: its holes cannot
    serve a new block (the caller empties it first). base = the bytes of a step whatever its rows (peak_line).
    Under the margin a measured pass still reads CRAWL_ROWS while dev_free leaves CRAWL_SPARE beside them: MIN_SLICE rows a pass read two
    68K prompts on a full card at ~200 tok/s for minutes, every other request queued behind them (a pass that does run out is run again smaller)."""
    margin += base
    fit = int((dev_free - margin) / max(row_bytes, 1.0)) - n_dec
    if fit < rows:
        spare = int((dev_free - base - CRAWL_SPARE) / row_bytes) - n_dec if row_bytes > 0 else 0
        return max(MIN_SLICE, fit, min(CRAWL_ROWS, spare, rows)), True
    return rows, False


def pack_slices(pres: list, rem: int, next_cut, feed) -> list:
    """Fill up to `rem` prompt rows first come, first served: `pres` in admission order, the oldest lane takes all it can (cut at its
    next split point), the rest goes to the next. Every lane segment adds a fixed cost to the mixed step, so a slice the budget cuts under
    MIN_SLICE rows is skipped: few long slices finish the prompts one by one where equal shares delay them all. A slice that is short
    because it ends the prompt or stops at its split point goes in: skipped, lanes with a split a few rows ahead would read one per step.
    Returns [(lane, part_ids, is_last), ...]."""
    out = []
    for ln in pres:
        if rem <= 0:
            break
        want = len(ln.s.ids) - ln.off                                  # rows the lane can read in this step
        cut = next_cut(ln)
        if ln.off < cut < ln.off + want:
            want = cut - ln.off
        t = min(want, max(rem, half_rows(ln) + 1))
        if t <= 0 or (out and t < MIN_SLICE and t < want):
            continue
        out.append((ln, feed(ln.s)[ln.off:ln.off + t], ln.off + t >= len(ln.s.ids)))
        rem -= t
    return out

class Tick:
    """Mixin before Admission: the common _tick over the adapter hooks listed in the module docstring."""

    def _read_again(self, fn, pk=None):
        return fn()                                                   # an engine that can give memory back runs a failed pick once more

    def _tok(self, ln, row):
        return int(ln.pick(row) if ln.pick is not None else token_argmax(row))

    def _accept_tok(self, ln, t):
        """(f) without the leave: Session.push, then the next input and the drafter; returns the finish reason or None"""
        r = self._push(ln.s, t)
        if not r:
            ln.nxt = t
            if ln.dr is not None:
                ln.dr.push([t])
        return r

    def _advance(self, ln, t):
        r = self._accept_tok(ln, t)
        if r:
            self._leave(ln, r)

    def _leave_many(self, done: list):
        for ln, r in done:                                            # an engine with one batched state leaves them in one change (Engine: one recast)
            self._leave(ln, r)

    def _step_in_flight(self) -> bool:
        return False                                                  # a decode step was launched before the last one was read (the torch pool; an MLX wave settles its own)

    def _prompt_behind_step(self) -> bool:
        return False                                                  # the prompts wait one tick behind a launched step to share the next forward

    def _compose(self, dec: list) -> list:
        """the lanes that decode this tick (Engine: after its batch composition change), in session order where they have one: the same sessions are the same
        set, whatever order their requests came in, and its captured graphs are found again"""
        return sorted(dec, key=lambda ln: getattr(ln, "sid", None) or 0)

    def _decode_end(self):
        pass

    _pf_gate = None                                                   # engine.scheduler.PrefillShareGate of a serving engine / wave (None: a bare tick)

    _long_gate = None                                                 # engine.scheduler.LongReadGate of an engine that packs long prompts beside decoders

    def _gate_facts(self) -> dict:
        return {}                                                     # PrefillShareGate.gate's smart / pc_on / grain: an engine whose followers wait at prefill time

    def _gate_prefills(self, pres: list, dec: list) -> list:
        """the prefilling lanes this tick may advance, in order: the decoders' wall share first, then bound_cold_prefills"""
        if self._pf_gate is None:
            from kyojin_core.engine.scheduler import bound_cold_prefills
            return bound_cold_prefills(pres)
        return self._pf_gate.gate(pres, dec, **self._gate_facts())

    def _prefill_lanes(self, pres: list, dec: list) -> list:
        """(d) the lone prefiller of this tick: one lane, one chunk, so prompts finish one by one (equal shares delay every prompt to the
        end of the longest batch: 15 agent prompts of 35K rows, no first token before all are read)"""
        chosen = self._gate_prefills(pres, dec)[:1]
        if chosen and self._pf_gate is not None:
            self._pf_gate.ran()
        return chosen

    def _prefill_begin(self, pre):
        pass                                                          # before a lone prefiller's chunk (Engine: its cache / prefix lookup on the first one)

    def _lane_taps(self, ln):
        return None                                                   # no drafter taps (Engine)

    def _dr_taps(self, dr) -> bool:
        """True when the drafter reads the target's tap rows of every prompt row (a head with its own KV); a token-only drafter (n-gram
        copy) declares needs_taps False: a slice without taps never drops it"""
        return bool(getattr(dr, "needs_taps", True))

    def _spec_drop(self):
        pass

    def _spec_plain(self, dec: list):
        self._spec_drop()                                             # a round decodes plain: an engine may keep what the next drafted round replays

    def _drafting(self, dec: list) -> bool:
        return False                                                  # no drafted round to keep: a prompt shares the decoders' forward

    def _wait_prompts(self):
        pass                                                          # nothing queued to wait for

    def _drafter_lost(self, ln):
        pass                                                          # a lane lost its drafter in a mixed step (Engine: its session forgets it)

    _plan_ctx = 0                                                     # set when the ceiling was raised past it (Engine._raise_ctx)

    def _widen_lane(self, ln, rows: int) -> None:
        pass                                                          # an engine whose states are sized per session (BatchGraphEngine)

    def _resume_mark(self, ln):
        pass                                                          # a prompt pass ended short of the prompt's end (scheduler: lane_ops.mark_resume)

    def _mixed_end(self, dec: list, packed: list):
        pass                                                          # after a mixed step's marks (memory / trace accounting)

    def _lone_chunk(self, pre, rows: int) -> int:
        return rows                                                   # a lone prefiller's rows: the backend's solo plan (batch_engine: graph_spec.prefill_big_chunk)

    def _prefill_end(self, pre, budget: int) -> int:
        """end of the lone prefiller's next prompt chunk: the backend's chunk rows, cut at the lane's next split point"""
        return chunk_end(pre.off, len(pre.s.ids), cuts=(self._next_cut(pre),), step=max(1, int(self._lone_chunk(pre, self._lone_rows(budget)))))

    def _pack_prefills(self, pres: list, rem: int) -> list:
        from kyojin_core.engine.scheduler import bound_cold_prefills
        return pack_slices(bound_cold_prefills(pres), rem, self._next_cut, self._feed)

    def _batch_prefill(self, pres: list, dec: list) -> bool:
        """Optional hook called when prefilling lanes exist: return True when handled (tick returns early)."""
        return False

    def _last_row_decodes(self, ln) -> bool:
        """the one prompt row this lane has left (its prefix mark cut the prompt there) is a row of the next decode round: True = the lane is ready for it.
        No forward for that row alone while the decoders wait. Default: the prompt forward reads it"""
        return False

    def _step_encode(self):
        pass                                                          # no engine-side encode in steps (torch: BatchGraphEngine)

    def _runnable(self, pres: list) -> list:
        return pres                                                   # the prefilling lanes that have nothing to wait for

    def _encode_ahead(self, packed: list) -> None:
        pass                                                          # the pass encodes its images itself

    def _tick(self):
        self._step_encode()
        pres = []
        dec = []
        mix = False
        for ln in self._lanes():
            if self._plan_ctx and (rows := len(ln.s.ids) + len(ln.s.out) + PAST_CTX) > self._plan_ctx:
                self._widen_lane(ln, rows)                             # longer than planned: its states may grow to the served context
            if ln.s.handle.cancelled.is_set():
                self._leave(ln, "cancelled")
            elif ln.nxt is None and not (ln.off == len(ln.s.ids) - 1 and self._last_row_decodes(ln)):
                pres.append(ln)
            else:
                dec.append(ln)
        if pres and dec and (self._step_in_flight() or self._prompt_behind_step()):
            pres = []                                                 # the decode step launched ahead already holds the decoders' next rows: read first, the prompts go on next tick
        if pres and self._long_gate is not None:
            pres = self._long_gate.ready(pres, dec)
            if pres and dec and self._long_gate.unshown(dec, getattr(self, "_clock_now", time.perf_counter)()):
                pres = []                                             # some replies open with tokens that show nothing: their text comes before the next pass
        if pres:
            pres = self._runnable(pres)
        if pres:
            if self._batch_prefill(pres, dec):
                return
            budget = self._mix_budget()
            mix = budget > 0 and (dec or len(pres) > 1)
            if mix and not (dec and self._drafting(dec)):
                if self._tick_mixed(dec, pres, budget):
                    return
                pres = []                                              # no prompt row was read: the decoders go on as without one
            elif mix:                                                  # drafts pay: the prompts are read in their own pass, the decoders draft after it
                read = self._run_timed([], self._pack_prefills(pres, self._mix_rows(dec, budget)), self._wait_prompts)
                if read is False:
                    return
                if read is None:
                    pres = []
            elif pf_lanes := self._prefill_lanes(pres, dec):
                for i, pre in enumerate(pf_lanes):
                    if i and pre.s.handle.cancelled.is_set():
                        self._leave(pre, "cancelled")
                        continue
                    self._tick_prefill(pre, budget)
                dec = [ln for ln in self._lanes() if ln.nxt is not None]
        if dec:
            dec = self._compose(dec)
        if not dec:
            return
        res = self._spec_round(dec, bool(pres) and not mix)           # a prompt read apart for _drafting leaves the round as it was
        if res is None:
            self._spec_plain(dec)
            res = self._forward_decode(dec)
        done = None
        follow = self._follow
        accept_tok = self._accept_tok
        for ln, toks in res:                                          # (lane, its tokens of this tick in order): accepted until a finish reason
            follow(ln)
            for t in toks:
                r = accept_tok(ln, t)
                if r:
                    if done is None:
                        done = [(ln, r)]
                    else:
                        done.append((ln, r))
                    break
        if done is not None:
            self._leave_many(done)
        self._decode_end()

    def _follow(self, ln):
        """the drafter of a decoding lane reads the taps of its last forward row"""
        hn = self._lane_taps(ln)
        if ln.dr is not None and hn is not None:
            self._dr_optional(ln, ln.dr.feed, hn)

    def _dr_optional(self, ln, read, *args):
        """a drafter only buys speed: out of device memory while it reads, this lane drops it and decodes plain (the error used to fail every
        request of the pass)"""
        try:
            read(*args)
        except Exception as exc:                                      # noqa: BLE001
            if not is_oom(exc):
                raise
            ln.dr = None
            self._drafter_lost(ln)

    def _mix_rows(self, dec: list, budget: int) -> int:
        return max(MIN_SLICE, budget - len(dec))

    def _tick_mixed(self, dec: list, pres: list, budget: int) -> bool:
        """(c): decode rows + prompt slices of several prefilling lanes in one forward (weights read once, bounded activations).
        False: no slice was left to read (their images), nothing ran"""
        packed = self._pack_prefills(pres, self._mix_rows(dec, budget))
        if dec:
            return self._run_timed(dec, packed) is not None
        self._encode_ahead(packed)                                    # nobody waits for a token: not timed
        if packed:
            self._run_packed(dec, packed)
        return bool(packed)

    def _run_timed(self, dec: list, packed: list, wait=None) -> bool | None:
        """_run_packed while lanes decode (in the pass, or right after it: `wait` waits for its end), its seconds told to _long_gate.
        Image encoding runs before the clock starts so a long tower pass never shrinks the prompt-read budget.
        None: every slice left `packed` for its image, no pass ran; False: the pass failed"""
        self._encode_ahead(packed)
        if not packed:
            return None
        gate = self._long_gate
        now = getattr(self, "_clock_now", time.perf_counter)
        reads, t0 = gate.start(packed) if gate is not None else (), now()
        if not self._run_packed(dec, packed):
            return False
        if wait is not None:
            wait()
        if reads:
            gate.passed(reads, now() - t0)
        return True

    def _run_packed(self, dec: list, packed: list) -> bool:
        """one forward over the decode rows and the packed prompt slices [(lane, part, is_last)], then every lane follows its rows; False = it failed"""
        for ln, part, _ in packed:
            cuts = sorted(c for c in self._sub_cuts(ln, ln.off, ln.off + len(part)) if ln.off < c < ln.off + len(part))
            if cuts:
                self._tap_marks(ln, ln.off, ln.off + len(part), cuts)
        res = self._forward_mixed(dec, packed)
        if res is None:
            return False                                              # the forward failed: the adapter ended its lanes (MLX), the tick ends
        out, toks = res
        for ln, part, last in packed:
            old_off = ln.off
            ln.off += len(part)
            hn = self._lane_taps(ln)
            if ln.dr is not None and self._dr_taps(ln.dr) and (hn is None or int(hn.shape[0]) != len(part)):
                ln.dr = None                                          # no taps for every row of the slice: the head cannot follow this prompt, plain decode
                self._drafter_lost(ln)
                if (stats := getattr(self, "stats", None)) is not None:
                    bump_stat(stats, "drafter_dropped_taps")
            self._follow_slice(ln, old_off, hn, last)
            if not last:
                self._resume_mark(ln)                                 # the pass ends here: nothing is split for it
        self._mixed_end(dec, packed)
        for i, ln in enumerate(dec):
            self._follow(ln)
            self._advance(ln, toks[i])
        for ln, _, last in packed:
            if last:
                self._advance(ln, self._read_again(lambda: self._tok(ln, self._lane_row(out, ln)), getattr(ln, "pick", None)))
        return True

    def _sub_cuts(self, ln, a: int, b: int) -> list:
        """split points inside the prompt rows [a, b) that one forward read in one piece (an adapter whose marks need no split leaves them out of
        _next_cut): the drafter and _slice_marks then follow the rows in pieces, in the split slices' order. Default: none"""
        return []

    def _tap_marks(self, ln, a: int, b: int, cuts) -> None:
        """before a forward that reads the prompt rows [a, b) of a lane past its _sub_cuts: ask the lane's state to tap them inside the forward
        (b = a: clear). Default: nothing (a pool whose marks need no state taps)"""
        return None

    def _dr_read(self, ln, taps, p0: int, last: bool) -> None:
        """the lane's drafter reads the taps of the prompt rows from p0 (last: they end the prompt); a cold-resumed head (hb > 0) reads them in
        its own frame (row 0 = prompt row hb)"""
        dr = ln.dr
        if dr is None:
            return
        hb = int(getattr(dr, "hb", 0) or getattr(ln, "hb", 0) or 0)
        at = p0 - hb
        if last:
            dr.state.n_ctx = at
            self._dr_optional(ln, dr.feed, taps)
        elif (pc := getattr(dr, "prefill_chunk", None)) is not None:
            self._dr_optional(ln, pc, taps, at)

    def _follow_slice(self, ln, a: int, hn, last: bool):
        """after the prompt rows [a, ln.off) of a lane: its drafter reads them (prefill_chunk, feed for the prompt's last rows), then _slice_marks;
        cut at the lane's _sub_cuts, piece by piece"""
        b = ln.off
        cuts = sorted(c for c in self._sub_cuts(ln, a, b) if a < c < b)
        whole = hn is not None and int(hn.shape[0]) == b - a
        lo = a
        for e in cuts + [b]:
            end = e == b
            tp = hn if not cuts or (end and not whole) else (hn[lo - a:e - a] if whole else None)
            ln.off = e
            if tp is not None:
                self._dr_read(ln, tp, lo, last and end)
            self._slice_marks(ln, tp, last and end)
            lo = e
        if cuts:
            self._tap_marks(ln, 0, 0, ())

    def _tick_prefill(self, pre, budget: int):
        """(d): one prompt chunk of a lone prefiller (cut at its next split point); its drafter follows every sub-chunk"""
        self._prefill_begin(pre)
        end = self._prefill_end(pre, budget)
        part = self._feed(pre.s)[pre.off:end]
        a0 = pre.off
        cuts = sorted(c for c in self._sub_cuts(pre, a0, end) if a0 < c < end)
        marked = set()
        if cuts:
            self._tap_marks(pre, a0, end, cuts)

        def on_chunk(ch_hn, p0, _sub_last):
            self._dr_read(pre, ch_hn, p0, p0 + int(ch_hn.shape[0]) >= len(pre.s.ids))

        def on_piece(ch_hn, p0, sub_last):                            # a forward chunk across _sub_cuts: the drafter's pieces, the marks between them
            n, lo = int(ch_hn.shape[0]), p0
            ends = [c for c in cuts if p0 < c <= p0 + n]
            for c in ends + ([] if p0 + n in ends else [p0 + n]):
                on_chunk(ch_hn[lo - p0:c - p0], lo, sub_last)
                if c in ends:
                    pre.off = c
                    self._slice_marks(pre, ch_hn[lo - p0:c - p0], False)
                    marked.add(c)
                lo = c
        cb = None if pre.dr is None else (on_piece if cuts else on_chunk)
        now = getattr(self, "_clock_now", time.perf_counter)
        t0 = now()
        row = self._forward_prefill(pre, part, cb)
        if row is None:                                               # nothing read: its image is not there yet, or the adapter ended that lane
            if cuts:
                self._tap_marks(pre, 0, 0, ())
            return
        if self._long_gate is not None and len(part) > CRAWL_ROWS:    # fewer rows are nearly all fixed cost
            self._long_gate.learn_alone(len(part), now() - t0)
        hn = self._lane_taps(pre)
        for c in cuts:
            if c not in marked:                                       # no drafter (no per-chunk callback): the marks after the forward
                pre.off = c
                self._slice_marks(pre, None, False)
        if cuts:
            self._tap_marks(pre, 0, 0, ())
        pre.off = a0 + len(part)
        last = pre.off >= len(pre.s.ids)
        self._slice_marks(pre, hn, last)
        if not last:
            self._resume_mark(pre)
        if last:
            self._advance(pre, self._tok(pre, row))
