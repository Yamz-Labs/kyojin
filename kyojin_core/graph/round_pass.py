"""The lazy-array pass of the one node walker (graph/batch.run_batch): submit points, per-kind profile, per-lane cuts and the backend inputs of one pass.
No array library here: `h` is the backend's CompiledRounds (knobs) and `h.XP` its OpTable (int32, is_dev, eval, async_eval, synchronize)."""
from __future__ import annotations

import bisect
import time

from ..engine.decode_plan import compute_seg_offsets, is_array_like
from .batch import run_batch


def _submit(xp, vals, outs):
    a = [v for o in outs if is_array_like(v := vals(o))]
    if a:
        xp.async_eval(*a)


class _Watch:
    """per-step hooks of a lazy pass: submit points (eager multi-session blocks), the flush before a host wait, the per-kind profile"""

    def __init__(self, xp, host_wait, tick, prof):
        self.xp, self.wait, self.tick, self.prof = xp, host_wait if tick is not None else (), tick, prof
        self.last, self.t0 = None, 0.0

    def before(self, s):
        if self.wait and self.last is not None and getattr(s, "block", None) in self.wait:
            _submit(self.xp, self.val, self.last)             # the device runs what is built so far while the host waits (SSD rows)
        if self.prof is not None:
            if not self.prof.get("_build_only"):              # build only: host time per kind without a device sync
                self.xp.synchronize()
            self.t0 = time.perf_counter()

    def after(self, s, val):
        self.val = val
        if self.prof is not None:
            if not self.prof.get("_build_only"):
                if arrs := [v for o in s.outs if is_array_like(v := val(o))]:
                    self.xp.eval(*arrs)
                self.xp.synchronize()
            k = getattr(s, "pattern", None) or s.block
            self.prof[k] = self.prof.get(k, 0.0) + (time.perf_counter() - self.t0)
            self.prof["#" + k] = self.prof.get("#" + k, 0) + 1
        elif self.tick is not None:
            self.tick(s.outs, val)
        self.last = s.outs


class RoundPass:
    """what a lazy-array round adds to the one walker (graph/batch.run_batch)"""

    def __init__(self, be, xp, *, out, head, traced, caps, host, watch):
        self.be, self.xp, self.out, self.head = be, xp, out, head
        self.traced, self.caps, self.host, self.watch = traced, caps, host, watch
        self.head_lanes = None

    def int32(self, v):
        return self.xp.int32(v)

    def arm_cut(self, offs) -> bool:
        """per-lane CED cut allowed: the head rows must be lane ends (re-pointed after a cut); \"all\" rows: no cut"""
        head = self.head
        if self.xp.is_dev(head):
            rows = [int(h) for h in head.tolist()]
            self.head_lanes = [bisect.bisect_right(offs, h) - 1 for h in rows]
            return all(h == offs[k + 1] - 1 for h, k in zip(rows, self.head_lanes))
        return isinstance(head, str) and head == "last"

    def recut(self, keep, new_seg, offs, pos):
        """the walker cut lanes to `new_seg` rows (`keep` of the old ones): positions, host tokens, taps offsets and head rows follow"""
        self.be._cur_pos = pos
        if self.host is not None:
            self.host = self.be._host_tokens = [self.host[i] for i in keep]
        if self.head_lanes is not None:
            self.head = self.xp.int32([offs[k + 1] - 1 for k in self.head_lanes])
        if self.caps is not None:
            self.caps["__seg__"] = list(new_seg)
        return self.head


def lazy_pass(h, lanes: list, toks: list, poss: list, prof: dict | None = None, R: int = 1, caps: dict | None = None, arrays=None,
              inputs: dict | None = None, out: str = "logits", head="all", seg_lens: list | None = None, flat=None):
    """lanes: Steppers; toks[i] = the next token of lane i (python int; R > 1: lane r owns rows r*R .. r*R+R-1, the spec verify rows t, d1 .. d(R-1)); poss[i] = its position.
    Returns the logits [N*R, V] (lazy). caps (a dict) receives the executor-captured values (the drafter taps) of the whole row block.
    arrays = (tokens, pos) device arrays: the pass is being traced by the compiler (batch_step_compiled): no host tokens, no submit points, and only the
    batch hooks marked compile_safe (a hook may keep python-side state); the others run the per-session loop (the T=1 block, traceable).
    seg_lens: optional per-lane row counts (ragged prefill, no padding); head may be 'all', 'last', or a device array of row indices.
    Any graph over per-lane states (lanes: anything with .ex, e.g. a drafter layer): toks may be a device array (device tokens: no host tokens),
    inputs = the graph's other inputs over the whole row block (e.g. {"x": rows}), out = the graph output returned.
    flat (graph/flat_rows.FlatRows): lanes with another number of rows each. toks / pos (or arrays) hold the flat rows, flat.pos / flat.host the grid's."""
    xp = h.XP
    execs = [ln.ex for ln in lanes]
    e0 = execs[0]
    be = e0.be
    traced = arrays is not None
    dev_toks = not traced and xp.is_dev(toks)
    if traced:
        tokens, pos = arrays
    else:
        tokens = toks if dev_toks else xp.int32(list(toks))
        pos = xp.int32(list(poss))
    every = h.BATCH_SUBMIT_EVERY
    # eager multi-session pass: submit points while the rest is built; traced: none
    tick = None if traced else e0._submitter(every=every)
    if tick is None and not traced and every > 0:
        count = [0]                                               # no core device (the graph submitter returns None): direct submit points, same cadence

        def tick(outs, val):
            count[0] += 1
            if count[0] % every == 0:
                _submit(xp, val, outs)
    elif tick is not None:
        sub = tick

        def tick(outs, val):
            sub(outs, {o: v for o in outs if (v := val(o)) is not None})
    host = None if (traced or dev_toks) else list(toks)
    rp = RoundPass(be, xp, out=out, head=head, traced=traced, caps=caps, host=host,
                   watch=_Watch(xp, h._HOST_WAIT, tick, prof))
    cut_ok = seg_lens is not None and not traced and rp.arm_cut(compute_seg_offsets(seg_lens)[0])
    prev = {k: getattr(be, k, d) for k, d in (("_host_tokens", None), ("_cur_pos", None), ("_ced_ragged", False))}
    be._host_tokens, be._cur_pos, be._ced_ragged, be._cut_seg = host, pos if flat is None else flat.pos, cut_ok, None
    try:
        return run_batch(execs, seg_lens=seg_lens, rows=R, round_pass=rp, tokens=tokens, pos=pos, flat=flat, **(inputs or {}))
    finally:
        for k, v in prev.items():
            setattr(be, k, v)
        be._cut_seg = None
