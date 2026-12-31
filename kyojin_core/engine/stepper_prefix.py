# SPDX-License-Identifier: MIT
"""Prefix reuse of an engine that drives steppers: the chunked prompt read with its RAM snapshots, the disk tier checkpoints, the slot
save / load, the drafter tap tail. A stepper state is never trimmed: it is reused only when it holds exactly the shared prefix."""
from __future__ import annotations

from kyojin_core.engine.chunk import chunk_end, half_rows, read_prompt
from kyojin_core.engine.lane_ops import images_ahead
from kyojin_core.engine.marks import disk_row, end_mark, read_marks
from kyojin_core.engine.prefix_cache import prefix_digests
from kyojin_core.engine.prompt_read import tap_tail_add
from kyojin_core.engine.scheduler import wanted_prefix_key


YIELDED = "yielded"      # _feed_prompt stopped for a waiting request: the lane holds its prompt up to ln.off and goes on in a batch wave


class StateEntries:
    """engine.PrefixCache backend of a stepper engine: an entry (prefix ids, Stepper snapshot, tap_tail, ns) is kept as it is (arrays are immutable values, so a
    shallow snapshot is exact; the caller restores it into its stepper). Its bytes are its unique arrays, each billed once across entries (shared_parts)."""

    def __init__(self, parts):
        self.parts = parts                                             # (snapshot, tap_tail) -> {id: bytes} of its unique arrays
        self._parts = (None, None)                                     # (id of the entry nbytes just measured, its parts): one walk per store

    def snapshot(self, e):
        return e

    def restore(self, e):
        return e

    def nbytes(self, e) -> int:
        parts = self.parts(e[1], e[2])
        self._parts = (id(e), parts)
        return sum(parts.values())

    def shared_parts(self, e) -> dict:
        k, parts = self._parts
        self._parts = (None, None)
        return parts if k == id(e) else self.parts(e[1], e[2])

    def draft_snapshot(self, d):
        return d                                                       # a drafter prompt state (spec/tap_prompt): already a value

    def draft_nbytes(self, d) -> int:
        return sum(self.parts(d).values())


class StepperPrefixMixin:
    def _reset(self):
        self.st.restore(self.empty)
        self.fed = []
        self.fed_ns = self._prefix_ns()
        self.tap_tail = None

    def relieve_memory_pressure(self, incoming=()) -> None:
        """the backend's throttled memory-pressure check over this engine's prefix snapshots (engine thread). Spared: what a lane, a queued
        request or `incoming` (prompts being admitted) will still restore."""
        relieve = getattr(self.memory, "relieve_pressure", None)
        if relieve is None or not self._has_device():
            return

        def wanted():
            with self.cv:
                queued = [list(q.ids) for q in self.q]
            queued += [list(ids) for ids in incoming]
            lanes = self._lanes()
            return lambda key: wanted_prefix_key(key, lanes, queued, digest_fn=prefix_digests)

        relieve(self.prefix, wanted, self.stats, self.log)

    def slot_dump(self):
        from kyojin_core.engine import kv_disk
        if not self.fed:
            return None
        if self.fed_ns != self._prefix_ns():
            raise ValueError("the live state was read under another prefill mode (CED setting changed mid-state): not saved")
        if self.st.half_read:
            raise ValueError("the live state is half read (a cancelled prompt): not saved")
        tree, extras = kv_disk.mlx_dump(self.st.snapshot(), self.tap_tail)
        return list(self.fed), tree, extras

    def slot_template(self):
        from kyojin_core.engine import kv_disk
        return kv_disk.mlx_template(self.empty), None

    def slot_load(self, ids, tree, extras=None) -> int:
        from kyojin_core.engine import kv_disk
        try:
            self.st.restore(kv_disk.mlx_restore(tree))
        except Exception:
            self._reset()
            raise
        self.fed, self.tap_tail, self.fed_ns = list(ids), extras, self._prefix_ns()
        self._clear_snaps()
        return len(ids)

    def _disk_template(self):
        from kyojin_core.engine import kv_disk
        return (kv_disk.mlx_template(self.empty), None) if self.disk is not None and self._prefix_ns() == self.disk_ns else None

    def _disk_restore_into(self, st, ids, reached: int):
        """a deeper chunk-aligned disk checkpoint into stepper `st` (kv_disk.restore_checkpoint). Returns (new_reached, tap_tail)."""
        from kyojin_core.engine import kv_disk

        def write(tree, _extras, _n) -> bool:
            st.restore(kv_disk.mlx_restore(tree))
            return True
        reset = self._reset if st is self.st else lambda: self._wave_mod()._fresh_state(st)
        return kv_disk.restore_checkpoint(self.disk, ids, reached, write, reset, align=max(1, int(self.chunk_override or 1)),
                                          template=lambda: (kv_disk.mlx_template(self.empty), None), stats=self.stats, log=self.log)

    def _disk_flush(self, pend=None) -> None:
        """the request has its reply: kv_disk.end_of_request on the pending checkpoint, ONE per request, the deepest chunk-aligned prefix of its
        prompt, from the snapshot the RAM prefix cache already took (no extra snapshot or host copy inside the prefill loop). When the hot turn
        is coalesced under `block` stride, ensure its prompt-end mark is tracked in `_disk_mark_keys` so eviction / idle / shutdown flushes it."""
        from kyojin_core.engine import kv_disk
        if pend is None:
            pend, self.disk_pending = self.disk_pending, None
        if pend is None:
            return
        ids, snap, tail = pend
        ok = kv_disk.end_of_request(self.disk, ids, lambda: kv_disk.mlx_dump(snap, tail), self.stats, self.log)
        if not ok and self.disk is not None and ids and self.disk.wants(ids, len(ids), end=True, force_tail=True):
            key = prefix_digests(ids, [len(ids)])[0]
            if key in self.prefix.entries:
                self._disk_mark_keys.add(key)
            elif self.pc_on and not self._has_longer_disk_mark(key, ids):
                self._save_snap(ids, snap, tail, self.disk_ns, disk_mark=True)

    def _on_prefix_evict(self, key, entry, is_leaf: bool = True) -> None:
        """PrefixCache._evict hook: flush an evicted prompt-end / turn-cut leaf to disk with force_tail=True before dropping from RAM"""
        if self.disk is None or not entry or len(entry) < 4 or entry[3] != self.disk_ns:
            return
        if key not in self._disk_mark_keys or self._has_longer_disk_mark(key, entry[0]):
            return
        from kyojin_core.engine import kv_disk
        kv_disk.end_of_request(self.disk, entry[0], lambda: kv_disk.mlx_dump(entry[1], entry[2]), self.stats, self.log, force_tail=True)

    def _flush_dirty_leaves(self) -> int:
        """flush dirty resident prompt-end / turn-cut leaves to disk with force_tail=True (called on idle and clean shutdown)"""
        if self.disk is None:
            return 0
        from kyojin_core.engine import kv_disk
        flushed = 0
        pend, self.disk_pending = self.disk_pending, None
        if pend is not None:
            if kv_disk.end_of_request(self.disk, pend[0], lambda p=pend: kv_disk.mlx_dump(p[1], p[2]), self.stats, self.log, force_tail=True):
                flushed += 1
        for _k, entry in self._disk_mark_leaves():
            if not entry or len(entry) < 4 or entry[3] != self.disk_ns:
                continue
            if kv_disk.end_of_request(self.disk, entry[0], lambda e=entry: kv_disk.mlx_dump(e[1], e[2]), self.stats, self.log, force_tail=True):
                flushed += 1
        return flushed

    def _append_taps(self, rows, pos0: int):
        self.tap_tail = tap_tail_add(self.tap_tail, rows, pos0, int(self.st.tap_window or 128))

    def _tap_tail_chunks(self):
        if self.tap_tail is None:
            return None
        base, chunks, tot = self.tap_tail
        return base, chunks, tot

    def mark_lane(self, ln, pos: int, tail) -> None:
        """the lane's state after its first `pos` prompt rows: a prefix snapshot and, on the chunk grid, the request's disk checkpoint"""
        try:
            snap, half = ln.st.snapshot(), half_rows(ln)
            tail = None if half else tail                              # the taps come from the half that was not read
            cuts, n = ln.s.cuts or (), len(ln.s.ids)
            row, grid = disk_row(n, cuts), pos % max(1, int(self.chunk_override or 1)) == 0
            if pos != row or row in cuts or grid:                      # (a raw prompt's disk row is no point another prompt shares)
                self._save_snap(ln.fed, snap, tail, ln.fed_ns, cut=pos in cuts, disk_mark=(pos == row or pos in cuts))
            if not half and self.disk is not None and ln.fed_ns == self.disk_ns and (pos == row or (grid and pos < row)):
                ln.disk_pending = (list(ln.fed), snap, tail)           # the deepest of this prompt's points up to its disk row
        except Exception:                                              # noqa: BLE001  (a snapshot failure only costs the reuse)
            pass

    def _piece_rows(self, rows: int) -> int:
        """the rows of the next prompt pass: `rows`, or less where the backend's memory has no room for a pass that long (memory.piece_rows)"""
        fit = getattr(getattr(self, "memory", None), "piece_rows", None)
        return rows if fit is None else fit(rows)

    def _feed_prompt(self, ln, marks):
        """read ids[ln.off:] of a lone lane over the live state, in pieces ending at absolute multiples of the full chunk C (preserves 1u single-sweep TTFT and
        off==0 causal SDPA); marks() = lane_ops.mark_slice after each piece, over the points planned here (ln.leads). A 1-slot server keeps a raw
        prompt's end state with its last logits (solo_resend_point, no split: an identical re-send reads nothing); ln.off == len(ids) returns those
        logits. Returns the last logits, None when cancelled, YIELDED when a request waits for this read (_promote_now; never with image rows left,
        and only on a whole state)."""
        s, start = ln.s, ln.off
        C, ids = max(1, int(self.chunk_override or 1)), s.ids
        n = len(ids)
        feed = s.rids if s.vl else ids                 # an image request: the model reads the image token, the keys stay virtual
        if start >= n and self._whole_lg is not None:  # the same prompt again (prefix_starts whole): its kept logits, nothing to read
            lg, self._whole_lg = self._whole_lg, None
            return lg
        keep, tcut = read_marks(n, start, C, self.n_snaps, s.cuts) if self.pc_on else (set(), 0)
        # a raw prompt (no turn cut) on 1 slot keeps its end state + last logits: an identical re-send (client retry, bench rep) re-read up to C
        # tokens (all of it at <= C). No split (the prefill stays the trunk's pieces, bit-identical): cost = the snapshot only. It never evicts
        # the prefix this prompt restored (a budget that holds one long snapshot): with no room for both it is the one dropped.
        at_end = end_mark(n, keep | ({tcut} - {0}), self.batch_slots, not tcut and not s.vl, self.solo_resend_point) if self.pc_on else ""
        end_spare = (self.prefix.last_key,) if at_end == "logits" and start > 0 and self.prefix.last_key is not None else ()
        cuts = {tcut, *(int(f) for f in s.forks if start < int(f) < n)} - {0}         # the turn cut, the divergence points of the prompt family
        ln.leads = sorted(p for p in keep | cuts if p > start)
        ns = self._prefix_ns()
        if start < n and self.fed_ns != ns:            # the state now mixes prefill modes: no snapshot or continuation of it matches any namespace
            ns = "mixed"
        self.fed_ns = ns
        if start < n and s.handle.cancelled.is_set():
            return None
        disk, drow = self.disk is not None and ns == self.disk_ns, disk_row(n, s.cuts or ())

        def plan(a, least=None):
            dcut = drow if self.disk is not None and a < drow else 0
            return chunk_end(a, n, (self._piece_rows(C),), sorted(cuts | ({dcut} - {0})), least=self.st.half_read if least is None else least)

        whole = cuts | set(s.cuts or ()) | {int(getattr(ln, "coal", 0) or 0), drow}       # these points end a whole forward: a short prompt may go on from them
        cancelled = s.handle.cancelled.is_set
        waiting = lambda pos: not images_ahead(s, pos) and self._promote_now(s)         # others wait and every row from pos on is text

        def forward(a, end):
            self.relieve_memory_pressure((ids,))
            follow = plan(end, 0) - end if self.st.half_ok and end < n and end not in whole and not cancelled() and not waiting(end) else 0
            if self.memory.CACHE_GOV:
                self.memory.cache_gov_update(None, end)
            with self.memory.prefill_cache_scope(None, end, end - a):
                return self.st.prefill(feed[a:end], **({"follow": follow} if follow else {}),
                                       **({"ahead": feed[end:end + C]} if self.st.prefill_ahead_ok and end < len(feed) else {}))

        def fed(lg, a, _b, pos):
            if self.st.aux and self.st.aux_rows:
                ar = self.st.aux_rows
                rows = self._join_rows(ar)
                if int(rows.shape[0]) != pos - a:                 # CED prefill (engine/ced.py): each chunk returns the taps of its tail rows only; the last chunk's are the contiguous ones
                    rows = ar[-1]
                self._append_taps(rows, pos - int(rows.shape[0]))
            self.fed.extend(ids[a:pos])
            ln.off = pos
            marks()
            if at_end and pos == n:
                self._save_snap(ids, self.st.snapshot(), self.tap_tail, ns, spare=end_spare, lg=lg if at_end == "logits" else None, disk_mark=True)
            if disk and (pos == drow or (pos == n and start <= drow)) and (ln.disk_pending is None or len(ln.disk_pending[0]) < drow):
                ln.disk_pending = (list(ids[:pos]), self.st.snapshot(), self.tap_tail)   # its disk row, whatever the alignment (the end when the read passed it)
        stop = lambda: not self.st.half_read and (cancelled() or waiting(ln.off))       # a half read state is completed first: it stays reusable
        lg, pos = read_prompt(n, start, plan, forward, fed, stop=stop)
        if pos >= n:
            return lg
        return None if cancelled() else YIELDED
