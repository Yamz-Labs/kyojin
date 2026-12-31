# SPDX-License-Identifier: MIT
"""Prefix-reuse, kept-session, slot-persistence, and session-lifecycle mixin for BatchGraphEngine."""
from __future__ import annotations

import functools
import gc
import types

from kyojin_core.engine import sched
from kyojin_core.engine.host_park import KEEP as PARK_KEEP
from kyojin_core.engine.lanes import bump_stat, exc_summary
from kyojin_core.engine.prefix_cache import Candidate, PrefixPolicy, common_prefix as _lcp, pick_rewindable, pick_source
from kyojin_core.spec.sampler import may_draft

from .batch_vram import session_drafter as _session_drafter


def _usable_hit(sess, ids, fed):
    """the prefix length a kept session's reuse_prefix would leave for `ids` (fed = the tokens it holds), WITHOUT touching it: the common prefix
    when the state moves back in place (row-counter KV, rings within their slack), else the deepest marked snapshot below it (psnap / lead
    marks). None = cannot tell (no executor state)"""
    from kyojin_core.spec.state_iface import rewinds_in_place
    ex = (sess or {}).get("ex")
    if ex is None or not isinstance(ex.state, dict):
        return None
    pos = int(sess.get("pos", 0) or 0)
    n = min(_lcp(fed, ids), len(ids) - 1, pos)
    if n <= 0:
        return 0
    if n >= pos or rewinds_in_place(ex.state, pos, n):
        return n
    marks = PrefixPolicy.carried_marks([sess.get("psnap"), *(sess.get("lead_snaps") or [])], fed, n)
    return max((len(e[0]) for e in marks), default=0)


def _pop_snaps(sess, leads: bool = False) -> None:
    """Drop prefix snapshots stored on a session dict (and optionally lead marks)."""
    if sess is None:
        return
    keys = ("psnap", "base_psnap", "lead_snaps") if leads else ("psnap", "base_psnap")
    for k in keys:
        sess.pop(k, None)


def _fresh_dr(dr):
    """Lightweight stand-in carrying only a drafter's kv_bytes_per_token for VRAM fit checks before cloning."""
    return types.SimpleNamespace(kv_bytes_per_token=dr.head_kv_bytes)


class BatchSlotsMixin:
    """Prefix reuse (kept sessions), slot dump/load, held-conversation parking, and session lifecycle helpers."""
    PARK_LEAST = 1024                                              # a shorter evicted conversation is read again: copying every one out cost -4 % on 4 / 8 users of one-off prompts
    PARK_SAME = 64                                                 # a prompt leaving a session's own prompt this many rows early is another conversation
    park = None                                                    # engine/host_park.HostPark: the conversations no session holds any more
    _oom_seen = _rearm_wait = 0                                    # device OOMs seen; finished requests left before drafting is tried again
    _oom_hold = _oom_extra = _oom_again = 0                        # after an OOM with several lanes: how many the card holds (0 = no hold), bytes more to keep free, steps run again in a row
    _mark_warned = False                                           # the one "prefix snapshot failed" log line went out
    headroom = None                                                # batch_vram.Headroom: device memory for the park / snapshot allocations

    def _rearm_spec(self) -> None:
        """BatchGraphEngine: drafting back on after an OOM; nothing to do without drafting sessions"""

    def _reserved(self, fn):
        return fn() if self.headroom is None else self.headroom.run(fn)

    # ------------------------------------------------------------------ prefix reuse (kept sessions)
    def _clone_or_close(self, dst_sid, src_sid, ids, *a, **kw):
        """clone_prefix into a session just opened for it; if the clone raises (an OOM, say) that session is closed before the error goes up,
        so a failed admission never leaks a pool slot (max_sessions would then refuse every later request)"""
        try:
            return self.pool.clone_prefix(src_sid, dst_sid, ids, *a, **kw)
        except BaseException:
            self.pool.close(dst_sid)
            raise

    def _active_source(self, ids):
        """(sid, psnap, n, fed) of the live session (a batch row, or the single session's running request) holding the longest usable prefix of ids:
        a shared-prefix snapshot (`psnap` / `base_psnap`, on a state that cannot be cut anywhere also its lead marks: a fork of a kept session holds
        the shared point only there) the ids start with, or on row-counter KV only the rows it has read. None when there is none."""
        sids = list(self.act.keys())
        if self.cur is not None and self.sid not in self.act:          # the lone request that popped the kept session: it is the source of the same wave's followers
            sids.append(self.sid)
        need_mark = self._pc_needs_snapshot()
        marks = []
        for sid in sids:
            sess = self.pool.sess.get(sid)
            if not sess:
                continue
            marks += [(sid, ps) for ps in (sess.get("psnap"), sess.get("base_psnap")) if ps and ps[0]]
            if need_mark:
                marks += [(sid, e) for e in sess.get("lead_snaps") or [] if 0 < len(e[0]) <= int(sess.get("pos", 0) or 0)]

        def rows():                                                    # row-counter KV only: clone at ANY length from what an active request has read
            return [(sl.sid, sl.s.ids[:sl.off] if sl.nxt is None else (list(sl.s.ids) + list(sl.s.out))[:int(self.pool.sess.get(sl.sid, {}).get("pos", 0))])
                    for sl in list(self.act.values())]
        return pick_source(ids, marks, None if need_mark else rows, sched.pc_min())

    def _clone_from_active(self, ids, spare=()):
        """Clone a shared prefix snapshot (`psnap` or `base_psnap`) from a currently active session when
        an earlier user in the same concurrent wave already popped the kept session (e.g. the lone lane's session)."""
        if sched.pc_keep() == 0:
            return None
        src = self._active_source(ids)
        if src is None:
            return None
        best_sid, best_ps, bn, fed = src
        if not self._spare_session(spare) and not self._spare_session():      # `spare` goes last: the live source is longer than what it holds of this prompt
            return None
        if fed is None:
            sess = self.pool.sess[best_sid]
            if best_ps is not sess.get("psnap") and best_ps is not sess.get("base_psnap"):
                fed = best_ps[0]                                       # a lead mark: the clone takes the state and sets it back there
        return self._clone_hit(best_sid, ids, *(((fed,), {"shared_point": True}) if fed is not None else ((best_ps[0],), {"psnap_override": best_ps})))

    def _clone_hit(self, src_sid, ids, a, kw=None):
        """open a session, clone src_sid's prefix into it: (sid, cached tokens) when it reaches KYOJIN_PC_MIN (the clone drafts from src_sid's head), else None (closed)"""
        dst_sid = self.pool.open()
        n = self._clone_or_close(dst_sid, src_sid, ids, *a, **(kw or {}))
        if n >= sched.pc_min():
            self.pool.sess[dst_sid]["_dr_src"] = src_sid
            self.prefix.donors[src_sid] += 1
            return (dst_sid, n)
        self.pool.close(dst_sid)
        return None

    def prefix_starts(self, ln, ids, lone=False, share=False, **_):
        """lane_ops.reuse_prefix over the pool: the kept sessions sharing a usable prefix with ids (>= KYOJIN_PC_MIN), each start giving (sid, cached tokens).
        share (batch mode): while session slots remain a matching kept session is cloned (it stays for the other users of the wave), or an active
        session's shared prefix snapshot. Kept candidates go in descending LCP order so an un-rewindable recurrent session (e.g. psnap longer than
        len(ids)-1) never shadows a shorter usable one.
        lone (a lone request): nothing unless the reuse covers sched.solo_need() tokens (>= sched.pc_solo_frac() of the prompt or >= sched.pc_solo_abs()
        tokens: the spec path is faster than plain decode on a short hit); a kept conversation whose usable hit falls short is left whole (no rewind)"""
        if sched.pc_keep() == 0:
            return
        gs = (self.pool.sess.get(self.sid) or {}).get("gspec")         # one slot whose session decodes plain (no draft head): a short hit costs nothing
        need = PrefixPolicy.reuse_floor(functools.partial(sched.solo_need, len(ids)), lone=lone, slots=self.nslots,       # a kept-slot hit keeps drafting (batched spec)
                                        drafts=None if gs is None else bool(gs.drafts), kept_drafts=self._batch_spec_ready(), least=sched.pc_min())   # or decodes plain
        ranked = self.prefix.ranked(ids, need, prefer=self.sid, prefer_need=sched.pc_min() if lone else None)   # the spec session keeps its draft head: no lone floor
        if not ranked:
            if share:
                yield "fork", functools.partial(self._clone_from_active, ids)
            return
        kept = [Candidate("kept", n, ent, ent[0] in self.act) for n, ent in ranked]
        src = self._active_source(ids) if share else None
        usable = lambda c: _usable_hit(self.pool.sess.get(c.ref[0]), ids, c.ref[1])
        reach = lambda c: c.tokens if (n := usable(c)) is None else n
        if share:
            kept = PrefixPolicy.by_reach(kept, usable)
        pinned = {kept[0].ref[0]}                                      # only the best source is pinned: with every matching kept session pinned a full pool (slots + 1) refused the clone of users past the first few, who then rewound the source in place (8u@32K: 3 of 8 users lost the prefix)

        def rewindable():
            ent = pick_rewindable([r for r in ranked if self._is_kept(r[1])], len(ids), self.pool.sess.get)     # no reset while another candidate fits
            return next((c for c in kept if c.ref is ent), None)

        def fork(c, least):
            if c.kind == "active":
                hit = self._clone_from_active(ids, pinned if least > reach(kept[0]) else ())   # a longer source than the best kept: that one is evicted last
            else:                                                      # the clone continues from the kept session's prompt-end mark, never a shorter coalesced snapshot
                hit = self._clone_hit(c.ref[0], ids, (c.ref[1],)) if self._spare_session(pinned) and c.ref[0] in self.pool.sess else None
            if hit is not None and hit[1] < least:
                self.pool.close(hit[0])
                hit = None
            return hit
        do = {"fork": fork, "take": lambda c, least: self._take_kept(c.ref, ids, least), "rewind": lambda c, _least: self._rewind_kept(c, ids, need, lone, usable)}
        for how, c, least in PrefixPolicy.tries(len(ids), kept, src and Candidate("active", src[2]), share=share, least=sched.pc_min(),
                                                usable=usable, rewindable=rewindable, asked=lambda c: int((self.pool.sess.get(c.ref[0]) or {}).get("asked", 0)),
                                                full=len(self.pool.sess) >= self.pool.max_sessions):
            yield how, functools.partial(do[how], c, least)

    def _is_kept(self, ent) -> bool:
        return any(e is ent for e in self.kept)

    def _take_kept(self, ent, ids, least):
        """the idle kept session `ent` goes on in place (the prompt is a prefix of its tokens); None: it could not reach `least`"""
        self.kept.remove(ent)
        if ent[0] == self.sid:
            self._park_held(ids, ent=ent)                          # the single session's own conversation (beyond this prompt) stays parked, as on the lone path
        self.pool.sess[ent[0]].pop("base_psnap", None)
        n = self.pool.reuse_prefix(ent[0], ids, ent[1])
        return self._settle(ent, ids, n, PrefixPolicy.outcome(n, least))

    def _settle(self, ent, ids, n: int, how: str):
        """execute PrefixPolicy.outcome on the kept session `ent`, which now holds ids[:n]"""
        if how == "take":
            return (ent[0], n)
        if how == "keep":
            self.kept.append([ent[0], list(ids[:n])])
        else:
            self._evict(ent, park=False)                              # a cut that failed: its states are not to be trusted
        return None

    def _rewind_kept(self, c, ids, need, lone, usable):
        """the kept session of candidate `c` is cut back to the prompt; None: a lone request and the reuse is not worth it"""
        chosen = c.ref
        if not self._is_kept(chosen):                                # a start tried before this one evicted or cut it
            return None
        single = chosen[0] == self.sid
        if not PrefixPolicy.may_rewind(functools.partial(usable, c), need, lone=lone, single=single):
            return None
        self.kept.remove(chosen)
        if lone and single:
            self._park_held(ids, ent=chosen)                              # the rewind below would drop the rest of the conversation it holds
        sess = self.pool.sess.get(chosen[0])
        prev_ps = sess.get("psnap") if sess is not None else None
        if not (lone and single) and prev_ps and _lcp(ids, chosen[1]) + self.PARK_SAME < len(prev_ps[0]):
            self._park_evicted(chosen)                                # another agent's history is about to be cut off this session
        if sess is not None:
            sess.pop("base_psnap", None)
        n = self.pool.reuse_prefix(chosen[0], ids, chosen[1])           # 0 = it could not rewind: the session was reset, a fresh one
        if sess is not None and prev_ps is not None and n >= len(prev_ps[0]):
            sess["base_psnap"] = prev_ps
        # any reuse counts in company, and on the single session when the speculative path continues from it, or when it has none (it decodes plain)
        gs = (self.pool.sess.get(self.sid) or {}).get("gspec")
        accept = not lone or (single and n >= sched.pc_min() and ((gs is not None and not gs.drafts) or self.pool.can_spec_prefix(self.sid, ids, n)))
        return self._settle(chosen, ids, n, PrefixPolicy.outcome(n, need, accept))

    # -- llama.cpp /slots: slot 0 = the most recently kept session
    def slot_dump(self):
        from kyojin_core.engine import kv_disk
        for sid, _ in reversed(self.kept):
            ps = self.pool.sess.get(sid, {}).get("psnap")
            if ps:
                tree = kv_disk.torch_dump(self.pool.sess[sid], len(ps[0]))
                if tree is not None:
                    return list(ps[0]), tree, None
        return None

    def slot_load(self, ids, tree, extras=None) -> int:
        from kyojin_core.engine import kv_disk
        self.prefix.forget(self.sid)
        if not kv_disk.torch_restore(self.pool.sess[self.sid], tree, ids, len(ids), device=self.pool.dev):
            raise ValueError("the slot file does not fit this engine's session states")
        kv_disk.pool_written(self.pool, self.sid)
        self.kept.append([self.sid, list(ids)])
        return len(ids)

    def _held_ids(self) -> list:                                      # Engine: slot_tokens / slot_erase read these
        return [e[1] for e in self.kept]

    def _drop_held(self) -> None:                                    # also after an OOM: the sessions go, their host copies stay
        self._drop_kept()

    def slot_erase(self) -> int:
        n = self.slot_tokens()
        self._drop_kept(park=False)
        if self.park is not None:
            self.park.clear()
        return n

    def prefix_disk_ok(self) -> bool:
        return sched.pc_keep() > 0

    def prefix_deeper(self, ln, ids, hit, tier=None, lone=False, rope_delta=0, **_):
        """a checkpoint of `tier` (default the disk) deeper than the RAM hit (the prefix a kept session REALLY holds after its rewind) is loaded into the single session (a lone
        request) or a new one; the RAM session it beat goes back to the kept list (with no session to spare the checkpoint takes its place).
        Returns the new hit."""
        reached = hit[1] if hit else 0
        if not lone and hit is not None and not self._spare_session():  # every other session is busy: restore into the hit's own session
            if hit[0] == self.sid or hit[0] not in self.pool.sess:
                return hit
            self._evict((hit[0], list(ids[:hit[1]])), park=False)      # it holds only rows the checkpoint holds too
            hit = None
        sid = self.sid if lone else self._open_session()
        if hit is not None and hit[0] != sid and hit[0] in self.pool.sess:
            self.kept.append([hit[0], list(ids[:hit[1]])])             # still holds ids[:reached] for a later request
        if lone:
            self._park_held(ids)                                       # the conversation the single session holds survives this request
        self.prefix.forget(sid)
        n = self._disk_restore(sid, ids, 0, rope_delta, tier)
        if n > reached:
            return (sid, n)
        return None if lone else (sid, 0)

    def prefix_checked(self, ln, hit, lone=False, pick=None, **_):
        """the drafter's say on the hit. None: read again from 0"""
        s = ln.s
        if lone and hit[0] == self.sid and may_draft(pick) and self._reread(s, hit[1]):
            self.stats["spec_reread"] += 1                             # on the speculative path: the drafter follows from here on
            self.log(f"graph engine: prefix hit of {hit[1]} tokens dropped, its drafter cannot continue from it: the prompt is read again to draft")
            return None
        if not ((lone and hit[0] == self.sid and self._single_continues(s, hit[1])) or self._hit_drafter_ok(hit, s, pick)):   # no drafter can continue from it (prefix cached by a prefill-only request): the slot gets its own
            return (self.sid, 0) if self._refuse_hit(hit, reset_self=True) else None
        if hit[1] > 0:
            self.stats["pc_hit"] += 1
        return self._onto_single(s.ids, hit) if lone else hit

    def _single_continues(self, s, cached: int) -> bool:
        """the single session's own drafter goes on from this hit on the single-session path. A drafter that serves lone requests only (not
        slot_head) says nothing about the batch heads: without this its hit was read again from 0 (a parked conversation gave nothing back)"""
        gs = (self.pool.sess.get(self.sid) or {}).get("gspec")
        dr = gs.dr if gs is not None else None
        can = getattr(dr, "can_reuse_prefix", None)                       # None on a drafter with no prefix rule (tokens only)
        return bool(can is not None and not dr.slot_head and cached > 0 and can(self._feed(s), cached))

    def prefix_empty(self, ln, ids, lone=False, **_) -> tuple:
        if not lone:
            return self._open_session(), 0
        self._park_held(ids)                                           # the conversation the single session holds survives this request
        self._reset_in_place()                                         # the same session, executor and captured graphs: the prompt reads from row 0
        return self.sid, 0

    def _park_held(self, ids, ent=None):
        """a lone request is about to overwrite the single session (no kept prefix, or a rewind below the conversation's prompt-end mark: an
        edited / compacted history, or another client sharing only the system prompt): the conversation it holds (`ent`, default its kept
        entry) is copied into a free session and kept, so that client's next turn still finds its prefix (2 agents taking turns used to lose
        it every time: 0.000 prefix reuse). The copy holds every row the session holds and shares its marks (read-only snapshots): its next
        turn starts from it as from the original. Needs KYOJIN_PC_KEEP >= 2 and a session to spare (a kept non-single session is evicted for it, never an
        active one) with room on the device for the copy (_copy_room); without either it is kept in host RAM."""
        if sched.pc_keep() < 2 or self.sid not in self.pool.sess:
            return None
        if ent is None:
            ent = next((e for e in self.kept if e[0] == self.sid), None)
        snap = (self.pool.sess[self.sid].get("psnap") or (None,))[0]
        if ent is None or not PrefixPolicy.save_first(ent[1], ids, free=False, mark=PrefixPolicy.held_mark(ent[1], snap), least=sched.pc_min()):
            return None                                                # nothing worth keeping, or the new prompt continues it (a turn, not a loss)
        full = len(self.pool.sess) >= self.pool.max_sessions and self.prefix.victim((self.sid,)) is None
        if full or not self._copy_room(self.sid, len(ent[1])):
            try:                                                       # no session or no device memory to spare: in host RAM
                self.park is not None and self._reserved(lambda: self.park.save(self.pool.sess[self.sid], ent[1], ids, PARK_KEEP, sched.pc_min()))
            except Exception as exc:                                   # noqa: BLE001  (a copy that failed costs a prefill, never the request)
                self.log(f"kv-park: not kept ({type(exc).__name__}: {str(exc)[:100]})")
            return None
        dst = self._open_session()
        n = self._clone_or_close(dst, self.sid, [*ent[1], -1], ent[1])     # -1: nothing is read after it, every row goes, the reply's too
        if n < sched.pc_min():
            self.pool.close(dst)
            return None
        self._carry(self.pool.sess[self.sid], self.pool.sess[dst], ent[1], n)
        for v in self.prefix.keep(dst, ent[1][:n], sched.pc_keep(), spare=(dst,)):
            self._evict(v)
        bump_stat(self.stats, "pc_park")
        return dst

    def _onto_single(self, ids, hit):
        """a lone request whose hit is a kept copy goes on in the single session when that one's decoder holds more captured graphs: a copy has
        none, and its first drafted rounds capture each of them inside the reply. What the single session holds is kept first, as before any lone
        overwrite (_park_held). No room for the move: the hit is served where it sits. -> the hit, on the session that holds it now"""
        sid, n = hit
        captured = lambda s: sum(g.live() for g in getattr((s or {}).get("gspec"), "_g", {}).values())
        src, own = self.pool.sess.get(sid), self.pool.sess.get(self.sid)
        if sid == self.sid or n <= 0 or own is None or captured(own) <= captured(src):
            return hit
        from kyojin_core.spec.state_iface import buffers_of, into_buffers
        self._park_held(ids)
        if not self._copy_room(sid, n, spare=self.sid):                # after _park_held, which takes room of its own
            return hit
        self._reset_in_place()
        had = buffers_of(own["ex"].state)
        if self.pool.clone_prefix(sid, self.sid, ids, ids[:n]) != n:
            self._reset_in_place()
            return hit
        into_buffers(own["ex"].state, had)                             # the captured graphs stay: they read these
        own.pop("dr", None)
        self._carry(src, own, ids, n, own["gspec"].dr)
        self.prefix.forget(sid)
        self.pool.close(sid)
        self._mark_dead()
        bump_stat(self.stats, "pc_hit_to_single")
        return self.sid, n

    def _carry(self, src: dict, dst: dict, ids, n: int, dr=None):
        """what goes with the first `n` rows of session `src` once they are copied into `dst`: the prefix marks still true of them (read-only
        snapshots, shared) and the draft head's context, into `dr` (None: a new head)"""
        for k in ("psnap", "base_psnap"):
            for ps in PrefixPolicy.carried_marks([src.get(k)], ids, n):
                dst[k] = ps
        dst["lead_snaps"] = PrefixPolicy.carried_marks(src.get("lead_snaps") or [], ids, n)
        self._park_drafter(src, dst, ids, n, dr)

    def _park_drafter(self, src: dict, dst: dict, ids, n: int, dr=None):
        """the copy keeps the source's draft head too (a copy of its context at the prompt mark): without it a later batched hit on the copy
        found no drafter to reuse or clone, and every batch holding that slot decoded plain (rtx q27 4u 155 -> 124 tok/s, sweep d12c6dc0)"""
        try:
            sd = _session_drafter(src)
            head = self.pool.spec_head
            if sd is None or head is None or not sd.slot_head:
                return
            from kyojin_core.spec.batch_spec import spec_fits_delta
            if not sd.can_reuse_prefix(list(ids[:n]) + [0], n):
                return
            if not spec_fits_delta(self.pool.g, [(dst["ex"], n + int(sd.depth) + 2, _fresh_dr(sd))], int(sd.depth)):
                return
            dr = head[0]() if dr is None else dr
            if dr.clone_from(sd, list(ids[:n]) + [0], n):
                dst["dr"] = dr
                bump_stat(self.stats, "pc_park_drafter")
        except Exception:                                              # noqa: BLE001  (a missing drafter only costs the speculative reuse)
            dst.pop("dr", None)

    def _spare_session(self, spare=()) -> bool:
        """evict kept sessions (oldest first; never the single session's nor one in `spare`) until the pool can open one; False: it still cannot"""
        while len(self.pool.sess) >= self.pool.max_sessions:
            if not self._evict_victim(spare):
                return False
        return True

    def _evict_victim(self, spare=()) -> bool:
        """evict the one kept session the cache picks (never the single session's nor one in `spare`); False: there is none"""
        victim = self.prefix.victim({self.sid, *spare})
        if victim is None:
            return False
        self.kept.remove(victim)
        self._evict(victim)
        return True

    def _park_victim(self, spare=()) -> bool:
        """_evict_victim for room that is only wanted: the session leaves once its copy is in host RAM; no copy: it stays, False"""
        victim = self.prefix.victim({self.sid, *spare})
        if victim is None or not self._park_evicted(victim):
            return False
        self._flush_session_leaf(victim[0])
        self.kept.remove(victim)
        self._evict(victim, park=False)
        return True

    def _open_session(self):
        if not self._spare_session():
            self._drop_kept()                                          # only the single session's entry is left: its marks go, as before
        return self.pool.open()

    def _park_evicted(self, ent) -> bool:
        """a kept session about to lose its state: the rows go to host RAM, and that conversation's next turn copies them back instead of
        reading them again (more conversations than sessions re-read their whole history every turn without it). True: it is there, or the host
        lacks fewer than PARK_LEAST of its rows: that fixed limit, not a measured read rate, leaves them to be read again (the users of a wave
        differ by their replies alone, and each copy costs ~0.1 s of the queue)"""
        sess = self.pool.sess.get(ent[0])
        if self.park is None or sess is None or sched.pc_keep() < 2:
            return False
        if len(ent[1]) < max(sched.pc_min(), self.PARK_LEAST) or len(ent[1]) - self.park.peek(ent[1]) < self.PARK_LEAST:
            return True
        try:
            if self._reserved(lambda: self.park.save(sess, ent[1], [], PARK_KEEP, sched.pc_min())):
                bump_stat(self.stats, "pc_park_evict")
                return True
            return self.park.covers(ent[1])
        except Exception as exc:                                       # noqa: BLE001  (a copy that failed costs a prefill, never the request)
            self.log(f"kv-park: not kept ({type(exc).__name__}: {str(exc)[:100]})")
        return False

    def _flush_session_leaf(self, sid) -> bool:
        """flush a resident session's prompt mark to disk with force_tail=True when no longer resident session extends it"""
        if self.disk is None:
            return False
        sess = self.pool.sess.get(sid)
        ps = sess.get("psnap") if sess else None
        if not ps:
            return False
        ids = ps[0]
        n = len(ids)
        from kyojin_core.engine.prefix_cache import common_prefix
        for other_sid, other_fed in self.kept:
            if other_sid == sid:
                continue
            osess = self.pool.sess.get(other_sid)
            ops = osess.get("psnap") if osess else None
            oids = ops[0] if ops else other_fed
            if len(oids) > n and common_prefix(oids, ids) == n:
                return False
        from kyojin_core.engine import kv_disk
        return kv_disk.pool_end_of_request(self.disk, self.pool, sid, self.stats, self.log, force_tail=True)

    def _flush_dirty_leaves(self) -> int:
        """flush dirty resident chain leaves to disk with force_tail=True (called on idle and clean shutdown)"""
        if self.disk is None:
            return 0
        flushed = 0
        for sid, _ in list(self.kept):
            if self._flush_session_leaf(sid):
                flushed += 1
        return flushed

    def _evict(self, ent, park: bool = True):
        self.prefix.donors.pop(ent[0], None)                        # the handle's next tenant starts with no clones
        if park:
            self._flush_session_leaf(ent[0])
            self._park_evicted(ent)
        if ent[0] != self.sid:                                         # the single-session (speculative) session lives for the engine's life
            self.pool.close(ent[0])
        else:
            _pop_snaps(self.pool.sess.get(self.sid))                   # release pinned recurrent snapshot on self.sid eviction / OOM drop
        if hasattr(self, "_mark_dead"):
            self._mark_dead()

    def _keep_or_close(self, sl):
        """a finished request's session: keep it (state + fed tokens) for the next turn, up to KYOJIN_PC_KEEP sessions, else free its KV (never the single-session one)"""
        self._rearm_spec()
        k = sched.pc_keep()
        if k == 0:
            if not sl.keep:
                self.pool.close(sl.sid)
            return
        self._note_kept(sl.sid, sl.s)

    def _mark(self, sid, s, n: int | None = None, hn_last=None, lead: bool = False):
        """Snapshot the turn-cut (or prompt-end) state for recurrent/hybrid prefix reuse. lead: an earlier turn cut
        of the prompt (state_iface.mark_prefix(lead=True)), the prompt-end mark untouched"""
        if sched.pc_keep() <= 0 or sid not in self.pool.sess:
            return
        from kyojin_core.spec.state_iface import mark_prefix
        from kyojin_core.server.slots import free_bytes
        free = free_bytes(self.pool.dev)                # the lead marks' byte cap follows what the device still has
        if lead:
            try:
                self.stats["pc_lead_snapshot_bytes"] = self._reserved(lambda: mark_prefix(self.pool.sess[sid], s.ids[:n], lead=True, free=free))
            except Exception:                                          # noqa: BLE001  (a snapshot failure only costs the reuse)
                self.pool.sess[sid].pop("lead_snaps", None)
            return
        try:
            self.stats["pc_snapshot_bytes"] = self._reserved(lambda: mark_prefix(self.pool.sess[sid], s.ids[:n] if n is not None else s.ids, free=free))
            dr = self.pool.sess[sid].get("dr")
            gs = self.pool.sess[sid].get("gspec")
            if dr is not None and hn_last is not None and dr.mark_prefix is not None and not (gs is not None and gs._hb and getattr(dr, "cold_resume", None) is None):
                self._reserved(lambda: dr.mark_prefix(int(n if n is not None else len(s.ids)), hn_last[-1:]))
        except Exception as exc:                                       # noqa: BLE001  (a snapshot failure only costs the reuse)
            if not self._mark_warned:
                self._mark_warned = True
                import traceback
                self.log(f"prefix snapshot failed (reuse lost): {exc_summary(exc, 200)} | {traceback.format_exc()[-600:]}")
            _pop_snaps(self.pool.sess.get(sid))

    def _note_kept(self, sid, s):
        sess = self.pool.sess.get(sid) or {}
        pos, sess["asked"] = int(sess.get("pos", 0)), len(s.ids)
        # a batch session never evicts the single speculative session's conversation: a lone next turn continues it in place (spec); on a batch session's hit
        # it decodes plain. That session takes no seat of the batch either: each burst would close one session of its own set, and the next capture new graphs
        spare = (self.sid,) if sid != self.sid and self.pool.spec_head is not None else ()
        seats = sched.pc_keep() + any(e[0] in spare for e in self.kept)
        over = self.prefix.keep(sid, (list(s.ids) + list(s.out))[:pos], seats, spare=spare)
        self._disk_save(sid)
        for v in over:
            self._evict(v)

    kept = property(lambda self: self.prefix.resident, lambda self, v: setattr(self.prefix, "resident", list(v)))   # engine.PrefixCache resident tier

    def _drop_kept(self, park: bool = True):
        for ent in self.kept:
            self._evict(ent, park=park)
        self.kept.clear()
        if hasattr(self, "_mark_dead"):
            self._mark_dead()

    def _reset_in_place(self):
        """the single session starts a new conversation: its states read from row 0 again (what GraphSpec.generate does for a prompt without a hit),
        its executor, KV capacity and captured graphs stay (a new session recaptures them: ~0.3 s before the first token and slower rounds)"""
        from kyojin_core.spec.state_iface import reset_states
        self.prefix.forget(self.sid)
        ss = self.pool.sess.get(self.sid)
        if ss is None:
            self.sid = self.pool.open()
            return
        _pop_snaps(ss, leads=True)                                     # first: a mark still held takes a copy of its index rows (tokidx_static.own)
        ss.pop("park_rows", None)                                      # the host buffers of a restored park: outside the park budget once dropped
        reset_states(ss["ex"].state)
        ss["pos"], ss["logits"] = 0, None
        from kyojin_core.graph.sessions import drop_tap_rows
        drop_tap_rows(ss)

    def _reset_session(self):
        """drop the session's executor, KV and captured graphs (weights stay in the backend cache) and open a fresh one"""
        self.prefix.forget(self.sid)                                # its kept entry named the closed session
        self.pool.close(self.sid)
        if hasattr(self, "_reclaim_dead"):
            self._reclaim_dead()
        else:
            gc.collect()
            self._empty_cache()
        self.sid = self.pool.open()
