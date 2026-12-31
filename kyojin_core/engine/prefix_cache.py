# SPDX-License-Identifier: MIT
"""PrefixCache (WP A1/A4): LRU / chain-ordered snapshots of a session cache, keyed by (length, blake2b of the token prefix), under a byte cap.
Extracted from kyojin_mlx.serve.engine (tree d1288543) without behaviour change; no mlx import: the backend gives snapshot / restore / nbytes. The disk tier is engine/kv_disk (its engines restore after this lookup: kv_disk.restore_deeper).
Eviction order under the cap (`evict_env`: the env var read per eviction; None = lru): lru | chain (a snapshot a longer one of the same chain extends goes
first) | clock (oldest first, but one restored since the scan last passed it gets a second chance; the newest is never the victim).
Head reserve (every order): a short snapshot that was restored (a system prompt / tool list many sessions share) goes after every other one, so long
prompts cannot flush it; bounded by HEAD_TOKENS and 1 / HEAD_SHARE of the longest entry's length per entry, HEAD_KEEP entries (and max_entries // 8) and limit / HEAD_SHARE bytes.
block=0: no grid, every snapshot length is a cut (`off`): the caller decides where snapshots are taken (MlxEngine).
`ns`: the prefill namespace the entries were read under; storing under another one drops them all, a lookup under another one misses."""
from __future__ import annotations

import collections
import hashlib
import itertools
import os
from typing import NamedTuple

import numpy as np


def common_prefix(a, b) -> int:
    """the number of leading tokens a and b share (1024-token slices compared first: a 32K prompt in ~32 list compares)"""
    n, lo = min(len(a), len(b)), 0
    while lo + 1024 <= n and a[lo:lo + 1024] == b[lo:lo + 1024]:
        lo += 1024
    while lo < n and a[lo] == b[lo]:
        lo += 1
    return lo


def shared_point(a, b, G: int = 1) -> int:
    """the G-floor of the prefix two prompts share, each keeping at least its last token to read (0 = none): where one of them can snapshot
    and the other restore"""
    G = max(1, int(G))
    return (min(common_prefix(a, b), len(a) - 1, len(b) - 1) // G) * G


class Candidate(NamedTuple):
    """one way to start a prompt, listed by a backend: kind ("live" = the state goes on, "snap", "kept", "active", "disk"), the prompt tokens
    it reaches, busy (it serves a request in flight: fork it, never rewind it) and the backend's handle"""
    kind: str
    tokens: int
    ref: object = None
    busy: bool = False


class PrefixPolicy:
    """THE decisions on prefix reuse and shared-prefix holding of every engine. A backend lists its candidates and executes take / save /
    drop; what differs by device is a parameter (grain, floor, cost in memory of a save)."""

    @staticmethod
    def wait_point(ids, held: int, head, at: int, G: int = 1, least: int = 1) -> int:
        """the point the request `ids` (it holds `held` rows) waits for behind the prompt `head` being read (at row `at`), 0 = do not wait.
        Used to hold a queued request (engine.scheduler), to skip a follower's prefill (engine.sched.leaders) and to plan the snapshot the
        leader saves for it (engine.sched.want_points). G / least: the grain a state can be snapshotted at and the shortest point worth a
        wait (an engine that forks at any length: 1 / KYOJIN_PC_MIN; one that snapshots at chunk edges: the chunk / 1)."""
        p = shared_point(ids, head, G)
        return p if p >= least and p > at and p > held else 0

    @staticmethod
    def reread_pays(cached: int, n_new: float, prefill, spec, plain) -> bool:
        """time cost of a candidate that decodes slower: reading its `cached` tokens again (at the prefill rate) costs less than what the
        faster speculative decode saves on n_new tokens. Rates in tokens/s; one unmeasured (None / 0): False, keep the candidate."""
        if not (prefill and spec and plain) or spec <= plain:
            return False
        return cached / prefill < n_new * (1.0 / plain - 1.0 / spec)

    @staticmethod
    def longest(*cands):
        """the candidate reaching furthest; equal length: the first listed (the cheaper one: live before snapshot, RAM before disk)"""
        return max((c for c in cands if c is not None), key=lambda c: c.tokens, default=None)

    @staticmethod
    def by_reach(kept, usable):
        """the kept candidates, the one a copy can start furthest from first (ties: as listed). Not the rows shared: a longer match whose mark
        near the end was dropped (lead_snaps_mb) starts lower than a shorter match that still holds its own"""
        return sorted(kept, key=lambda c: c.tokens if (n := usable(c)) is None else n, reverse=True)

    @staticmethod
    def tries(n_ids: int, kept, active, *, share: bool, least: int, usable, rewindable, asked=lambda c: 0, full=False):
        """the ordered (how, candidate, tokens it must give) to try for a prompt of n_ids tokens with `kept` sessions (longest first), until
        one gives that much. "fork": copy the source, which stays for others; "take": continue an idle one in place; "rewind": the last
        resort, cut a kept one back. share: other requests may want the same source (a batch wave). usable(c) = tokens a rewind of c would
        leave (None: unknown); rewindable() = the longest kept one that can be cut without a reset (None: none), asked only when reached.
        asked(c) = the prompt length of the last request of c (0: unknown); full: a copy would take the session of another kept conversation."""
        best = kept[0]
        if share:
            held = best.tokens if (n := usable(best)) is None else n        # what a copy of it gives: its marks may stop short of the shared prefix
            if active is not None and active.tokens > held:                 # a live session gives more than any kept one
                yield "fork", active, held + 1
            if not best.busy and best.tokens == n_ids and (u := usable(best)) is not None and u >= least:
                yield "take", best, least                                   # the prompt is inside its own conversation: a fork would evict another
            if full and not best.busy and PrefixPolicy.reply_only(best.tokens, asked(best)) and (u := usable(best)) is not None and u >= least:
                yield "rewind", best, 0                                    # the next turn of its own conversation: a copy would take the session of a user who is not back yet
            for c in kept:
                yield "fork", c, least
        chosen = rewindable()
        if chosen is None:
            if share:
                yield "fork", Candidate("active", 0), best.tokens           # a shorter shared point is never taken over a kept prompt-end mark
            chosen = best
        yield "rewind", chosen, 0

    @staticmethod
    def reuse_floor(solo_need, *, lone: bool, slots: int, drafts, kept_drafts: bool, least: int) -> int:
        """the tokens a kept session must give to be taken. In company: `least`. A lone request leaves the speculative single session only
        for solo_need(floor) tokens; floor (the absolute limit) is off when that session drafts (drafts True; None: unknown) and a kept one
        would not (kept_drafts). One slot that decodes plain anyway: a short hit costs nothing."""
        if not lone or (slots <= 1 and drafts is False):
            return least
        return solo_need(floor=kept_drafts or not drafts)

    @staticmethod
    def may_rewind(usable, need: int, *, lone: bool, single: bool) -> bool:
        """asked before a rewind drops the rest of a conversation: False when the lone request would refuse the result anyway.
        usable() = tokens the rewind would leave (None: unknown); single: the speculative single session (parked first, so never refused here)"""
        if not lone or single:
            return True
        n = usable()
        return n is None or n >= need

    @staticmethod
    def outcome(n: int, need: int, accept: bool = False) -> str:
        """a kept session now holds the first n tokens of the prompt: "take" it (it reaches `need`, or `accept`: any reuse counts), else
        "keep" it for a later request, "drop" it when it holds nothing"""
        if accept or (n and n >= need):
            return "take"
        return "keep" if n > 0 else "drop"

    @staticmethod
    def held_mark(held, snap) -> int:
        """the length a next turn of the conversation `held` must match it to: its prompt-end snapshot `snap` when that is a prefix of it (the
        reply after it is re-rendered by the template, rarely token for token), else all of it"""
        return len(snap) if snap and 0 < len(snap) <= len(held) and common_prefix(snap, held) == len(snap) else len(held)

    @staticmethod
    def save_first(held, ids, ns_ok: bool = True, *, free: bool, mark: int = 0, least: int = 1) -> bool:
        """whether the state holding `held` is saved before the prompt `ids` overwrites it: a save that allocates nothing (`free`: the arrays
        are values) always; a copy only when the take would lose it (worth `least` tokens, and ids leaves it below `mark`)"""
        if not ns_ok or not held:
            return False
        return free or (len(held) >= least and common_prefix(held, ids) < mark)

    @staticmethod
    def reply_only(n: int, asked: int, slack: int = 64) -> bool:
        """a state cut back to `n` rows loses only what was generated after its last prompt of `asked` tokens (slack: the generation prompt the template
        ends it with): the conversation went on without those rows, no save of them is worth its bytes"""
        return n + slack >= asked > 0

    @staticmethod
    def carried_marks(marks, held, n: int) -> list:
        """of the marks [(tokens, ...) | None] of a state that read `held`, those still true of a state holding held[:n]"""
        return [e for e in marks if e and 0 < len(e[0]) <= n and common_prefix(e[0], held) == len(e[0])]

    @staticmethod
    def standing_mark(ids, cuts, cached: int, cut: int, psnap, leads) -> tuple:
        """a request admitted on a state that already stands at ids[:cached] -> (rows to mark now, 0 = none; a lead mark; the prompt-end mark
        `cut` is taken). No later slice ends at `cached`, so a cut there (the prompt-end one, or a lead cut of a coalesced clone) is due now"""
        if cut and cached == cut:
            return 0 if psnap and psnap[0] == ids[:cut] else cut, False, True
        if cut and cached and cached < cut and cached in cuts and not any(e[0] == ids[:cached] for e in leads or []):
            return cached, True, False
        return 0, False, False

    @staticmethod
    def evict_last(pre: list, key, cut_keys: list, cut: bool) -> list:
        """the turn-cut snapshot keys a save of `pre` (key) spares: every one; a cut save also spares itself but not the older cuts of its
        own conversation, which it supersedes"""
        if not cut:
            return cut_keys
        own = set(prefix_digests(pre, sorted({k[0] for k in cut_keys if k[0] < len(pre)})))
        return [k for k in cut_keys if k not in own] + [key]


def pick_source(ids, marks, rows, pc_min: int):
    """the ONE choice of the live state a new request forks from (common to every engine; the backend's StateOps does the fork):
    `marks` = [(sid, token_tuple)] snapshots the sources hold (a mark usable only when ids start with all of it and extend past it);
    `rows` = callable -> [(sid, fed_tokens)] of sources whose state can be cut back to ANY length (row-counter KV), or None when the state
    needs a mark; it is read only when no mark reaches pc_min. -> (sid, mark_or_None, n, fed_or_None), the longest n >= pc_min (the first of
    equal length wins; a row source must beat the mark), None when nothing reaches pc_min."""
    best, bmark, bn, fed = None, None, 0, None
    for sid, mark in marks:
        n = common_prefix(mark[0], ids)
        if n == len(mark[0]) and n < len(ids) and n > bn:
            best, bmark, bn = sid, mark, n
    if (best is None or bn < pc_min) and rows is not None:
        for sid, f in rows():
            n = min(common_prefix(f, ids), len(ids) - 1)
            if n > bn:
                best, bn, fed = sid, n, f
    if best is None or bn < pc_min:
        return None
    return best, bmark, bn, fed


def pick_rewindable(cands, n_ids: int, sess_of):
    """the ONE choice among kept sessions ranked [(lcp, entry)] (entry[0] = sid): the longest whose state can still be cut to what it shares with the prompt.
    `sess_of(sid)` -> its session dict (pos, psnap = (tokens, snapshot) taken at a longer cut, lead_snaps) or None. A session whose mark is longer than the cut
    it would have to take, with no lead snapshot at or under that cut, would be reset by the rewind: another candidate that fits goes first. None: none fits."""
    for lcp_n, ent in cands:
        sess = sess_of(ent[0])
        if not sess:
            continue
        pos = int(sess["pos"])
        cap_n = min(lcp_n, n_ids - 1, pos)
        ps = sess.get("psnap")
        if cap_n < pos and ps is not None and len(ps[0]) > cap_n and not any(0 < len(e[0]) <= cap_n for e in sess.get("lead_snaps") or []):
            continue
        return ent
    return None


def prefix_digests(ids, lens) -> list:
    """[(n, digest)] for the ascending lengths `lens` (each <= len(ids)), with one incremental blake2b: O(len) for any number of lengths."""
    lens = list(lens)
    arr, h, prev, out = np.asarray(ids[:lens[-1]] if lens else (), dtype=np.int32), hashlib.blake2b(digest_size=16), 0, []
    for n in lens:
        h.update(arr[prev:n].tobytes())
        out.append((n, h.copy().digest()))
        prev = n
    return out


class PrefixCache:
    """LRU of cache snapshots at multiples of `block` tokens, keyed by (length, hash of the token prefix)."""

    def __init__(self, backend, block: int, budget_bytes, log=None, max_entries=None, evict_env=None, evict_mode="lru",
                 lone_slack: float = 1.0):
        self.backend, self.block, self.budget = backend, block, budget_bytes      # budget: bytes (math.inf = count-bounded only)
        self.max_entries = max_entries              # None = no count cap
        self.evict_mode = evict_mode                # eviction order when evict_env is None
        self.evict_env = evict_env                  # (env var, default) naming the eviction order; None = lru
        self.lone_slack = lone_slack                # a lone entry may stay up to lone_slack * budget (a long prompt keeps its one snapshot)
        self.marks = collections.Counter()          # key -> restores since the clock scan last passed it (evict=clock)
        self.reuse = collections.Counter()          # key -> lifetime restores (peek not counted); ranks the head reserve
        self.wanted = None                          # key -> True while a request in flight will still restore it (shrink evicts it last)
        self.on_evict = None                        # optional callback (key, snapshot) called when an evicted leaf (nchild == 0) leaves RAM
        self.ns = None
        self.log = log or (lambda *a: None)
        self.entries: collections.OrderedDict = collections.OrderedDict()   # key -> (snapshot, nbytes, draft snapshot)
        self.bytes = 0
        self.parts: dict = {}                       # key -> {id: bytes} of the shared segments an entry holds (fp4pool.SEG); `refs` counts the holders: a segment is billed once
        self.refs: dict = {}                        # id -> [holders, bytes]
        self.stale: set = set()                     # keys whose snapshot comes from a chunk that skipped its decoder half (ced_skip_dec=3): see `lookup`
        self.fallbacks = 0                          # lookups that passed over a stale snapshot they could not use (the answer is an earlier whole one, or none)
        self.off = collections.Counter()            # off-grid lengths (cuts) held in `entries` -> count; shrinks with eviction
        self.last_draft = None                      # draft snapshot of the entry the last lookup hit
        self.hits = self.misses = self.stored = 0
        self.sigs: dict = {}                        # key -> the chunk ends that built the snapshot (a tuple)
        self.parent: dict = {}                      # key -> key of the snapshot this one extends (same prompt chain, or the entry a request resumed from); read by the chain eviction order
        self.nchild = collections.Counter()         # key -> number of live snapshots that extend it ('superseded' while > 0)
        self.last_key = None                        # key of the memory entry the last lookup hit (None: miss)
        self.last_sig = None
        self.too_big = 0                            # snapshots not kept because one alone is over the budget (a long prefix: the next session prefills it again)
        self.off_grid_skipped = 0                   # flag pf_share: snapshots passed over because their length is not on the asking prompt's grid
        self.evicted: collections.OrderedDict = collections.OrderedDict()   # digest of an entry dropped by `shrink` -> length (bounded: EVICTED_KEEP); why a lookup missed
        self.fam: collections.OrderedDict = collections.OrderedDict()       # digest of a prompt's first block -> (prompt length, {length: digest}) of the last prompt asked (bounded: FAM_KEEP)
        self.reasons = collections.Counter()        # lookups by miss reason (status: prefix_reasons)
        self._first = True                          # no lookup since the process started
        self._keys = None                           # the prefix digests _lookup_memory computed for the prompt being asked (reused by the reason, no second hash)
        self.resident: list = []                    # resident tier (keep / ranked): [engine session handle, fed ids], oldest first
        self.donors = collections.Counter()         # handle -> sessions cloned from it; ranks the resident tier's head reserve
        self.resident_cap = 0                       # the session cap of the last keep()

    HEAD_TOKENS, HEAD_KEEP, HEAD_SHARE = 32768, 4, 8
    EVICTED_KEEP = 4096
    FAM_KEEP = 64

    def _cut(self, n: int) -> bool:
        """an off-grid length (counted in `off`)"""
        return not self.block or n % self.block != 0

    def _lens(self, n: int, above: int = 0) -> list:
        """ascending snapshot lengths L with above < L < n a lookup asks for: the grid multiples and the off-grid cuts held"""
        grid = range(self.block * (above // self.block + 1), n, self.block) if self.block else ()
        return sorted({*grid, *(b for b in self.off if above < b < n)})

    @staticmethod
    def hasher():
        return hashlib.blake2b(digest_size=16)

    def lookup(self, ids: list, ok=None, grid=None, above: int = 0, ns=None):
        """(length, cache) of the longest snapshot that is a proper prefix of ids, or (0, None). The cache is the caller's own.
        ok(b) -> bool (ced_skip_dec=3): whether a snapshot marked stale at b tokens may be used, i.e. the prompt after b starts with a chunk that rewrites the
        stale decoder rings; without `ok` a stale snapshot is never returned. A refused stale snapshot makes the answer the nearest earlier whole one (or 0).
        grid(b, sig) -> bool (flag pf_share): sig is the chunk path that built the snapshot (None = unknown). A snapshot is exact for the asking prompt only when that
        path is the prompt's own grid up to b: another partition (a cut the asking prompt does not have) leaves other bits in the cache than its solo prefill.
above: only snapshots longer than `above` tokens (the caller already holds that much). ns: the asking prefill namespace (another one misses)."""
        self.last_draft = None
        self.last_sig = None
        self.refused = 0
        self._keys = None
        b, cache = self._lookup_memory(ids, ok, grid, above, ns)
        tier = "mem" if b else "none"
        self.fallbacks += bool(self.refused)
        if b:
            self.hits += 1
            self.reuse[self.last_key] += 1
        else:
            self.misses += 1
        try:
            self._log_lookup(ids, b, tier)
        except Exception:                                               # noqa: BLE001  (a diagnostic line never costs the request)
            pass
        return b, cache

    def _log_lookup(self, ids: list, hit: int, tier: str) -> None:
        """One log line per request: `prefix: prompt=N hit=H tier=mem|none reason=...`. reason: hit | new (no earlier prompt shares the first block) |
        diverged (the last prompt that shared the first block differs at a token D in (lo, hi], block-granular; its length is logged) | evicted (the longest prefix
        of this prompt was a cache entry that `shrink` dropped) | restart (first request since the process started) | unstored (the last
        prompt of the family is a prefix of this one but no entry holds it) | short (no block boundary below the prompt). The digests are the ones the memory
        lookup already computed; on an empty memory tier they are hashed here (a miss pays seconds of prefill)."""
        n = len(ids)
        keys = self._keys
        if keys is None and n > self.block:
            keys = prefix_digests(ids, self._lens(n))
        mine = dict(keys) if keys else {}
        first = keys[0][1] if keys else None
        extra = ""
        if hit:
            reason = "hit"
        elif first is None:
            reason = "short"
        else:
            ev = next((k for k in reversed(keys) if k in self.evicted), None)
            fam = self.fam.get(first)
            if ev is not None:
                reason, extra = "evicted", f" evicted_len={ev[0]}"
            elif self._first:
                reason = "restart"
            elif fam is not None:
                plen, prev = fam
                common = sorted(set(prev) & set(mine))
                bad = next((L for L in common if prev[L] != mine[L]), None)
                if bad is None:
                    reason = "unstored"
                else:
                    ok_ = [L for L in common if L < bad]
                    reason, extra = "diverged", f" D_in=({ok_[-1] if ok_ else 0},{bad}] entry_len={plen}"
            else:
                reason = "new"
        self._first = False
        self.reasons[reason] += 1
        if first is not None:
            self.fam[first] = (n, mine)
            self.fam.move_to_end(first)
            while len(self.fam) > self.FAM_KEEP:
                self.fam.popitem(last=False)
        self.log(f"prefix: prompt={n} hit={hit} tier={tier} reason={reason}{extra}")

    def _lookup_memory(self, ids: list, ok=None, grid=None, above: int = 0, ns=None):
        n = len(ids)
        self.last_key = None
        if self.budget <= 0 or not self.entries or ns != self.ns:
            return 0, None
        keys = self._keys = prefix_digests(ids, self._lens(n, above))     # L < n: at least one token is left to prefill
        for key in reversed(keys):
            e = self.entries.get(key)
            if e is not None:
                if grid is not None and not grid(key[0], self.sigs.get(key)):
                    self.off_grid_skipped += 1
                    continue
                if key in self.stale and (ok is None or not ok(key[0])):
                    self.refused += 1
                    continue
                self.entries.move_to_end(key)
                self.marks[key] += 1
                self.last_draft = e[2]
                self.last_sig = self.sigs.get(key)
                self.last_key = key
                return key[0], self.backend.restore(e[0])
        return 0, None

    def store(self, key, cache, draft=None, stale: bool = False, sig=None, parent=None, ns=None, replace: bool = False, spare=()) -> None:
        """Keep a snapshot of `cache` under key. An existing entry of the key stays, unless it is stale and this one whole, or `replace` (the new one
        becomes the newest and carries the old one's restore marks). ns: the prefill namespace `cache` was read under (another one empties the cache first).
        spare: keys the eviction this store triggers takes last (any other entry goes first, the new one included)."""
        if ns != self.ns:
            self.clear()
            self.ns = ns
        if self.budget <= 0:
            self.clear()
            return
        carry = used = kids = 0
        if key in self.entries:
            if not replace and (stale or key not in self.stale):
                return
            if stale and key not in self.stale:                        # the whole snapshot held serves every prompt this one would
                self.entries.move_to_end(key)
                return
            carry, used, kids = self.marks.get(key, 0), self.reuse.get(key, 0), self.nchild.get(key, 0)
            self._remove(key)                                          # a whole snapshot replaces a stale one of the same prefix (or replace)
        snap = self.backend.snapshot(cache)
        size = self.backend.nbytes(snap) + (self.backend.draft_nbytes(draft) if draft is not None else 0)
        self._put(key, snap, size, None if draft is None else self.backend.draft_snapshot(draft), sig, parent, spare, kids=kids)
        if key in self.entries:
            if stale:
                self.stale.add(key)
            if carry:
                self.marks[key] = carry
            if used:
                self.reuse[key] = used

    def peek(self, ids: list, above: int = 0, ns=None, ok=None) -> int:
        """the length lookup(ids, ok, above=, ns=) would return, without counting a hit / miss or logging (a scheduler's hint)"""
        saved = (self.last_draft, self.last_sig, self.refused, self._keys, self.last_key)
        try:
            return int(self._lookup_memory(ids, ok, None, above, ns)[0] or 0)
        finally:
            self.last_draft, self.last_sig, self.refused, self._keys, self.last_key = saved

    def lookup_whole(self, ids: list, ns=None):
        """the cache stored under the whole of `ids` (the same prompt again), or None: only for callers that kept what reading the last token
        returned (its logits) with the snapshot, as `lookup` leaves at least one token to prefill. Counts as a hit (marks, recency, last_key)."""
        self.last_key = None
        if self.budget <= 0 or not ids or not self.entries or ns != self.ns:
            return None
        key = prefix_digests(ids, [len(ids)])[0]
        e = self.entries.get(key)
        if e is None or key in self.stale:
            return None
        self.entries.move_to_end(key)
        self.marks[key] += 1
        self.reuse[key] += 1
        self.last_draft, self.last_sig, self.last_key = e[2], self.sigs.get(key), key
        self.hits += 1
        return self.backend.restore(e[0])

    def drop(self, key) -> None:
        """Remove one entry (not an eviction: nothing is remembered in `evicted`)."""
        self._remove(key)

    def clear(self) -> None:
        """Drop every memory entry (not evictions)."""
        for key in list(self.entries):
            self._remove(key)
        self.marks.clear()

    # -- resident tier: whole sessions an engine keeps live after their request (state left in place, no snapshot copy), [handle, fed ids], oldest
    # first. The engine owns the handles: what this tier gives back (over the cap, a victim) is the engine's to release.
    def keep(self, h, fed, cap: int, spare=()) -> list:
        """Hold session h (it read `fed`); returns the oldest entries over `cap`, never one whose handle is in `spare`, taken off the tier."""
        self.resident.append([h, list(fed)])
        self.resident_cap = cap
        out = []
        while len(self.resident) > cap and (v := self.victim(spare)) is not None:
            self.resident.remove(v)
            out.append(v)
        return out

    def forget(self, h) -> None:
        """Drop the entries naming handle h (its state is gone or about to be replaced)."""
        self.resident[:] = [e for e in self.resident if e[0] != h]
        self.donors.pop(h, None)

    def victim(self, spare=()):
        """The oldest entry whose handle is not in `spare` (None: there is none); the head reserve only when nothing else is left."""
        free = [e for e in self.resident if e[0] not in spare]
        held = self._resident_heads()
        return next((e for e in free if e[0] not in held), free[0] if free else None)

    def _resident_heads(self) -> set:
        """the rule of _heads on whole sessions: the most cloned short ones (equal count: the shortest), HEAD_KEEP and cap // 8 at most"""
        keep = min(self.HEAD_KEEP, self.resident_cap // 8)
        if not keep or not self.donors:
            return set()
        top = min(self.HEAD_TOKENS, max((len(e[1]) for e in self.resident), default=0) // self.HEAD_SHARE)
        short = [e for e in self.resident if self.donors[e[0]] and len(e[1]) <= top]
        return {e[0] for e in sorted(short, key=lambda e: (-self.donors[e[0]], len(e[1])))[:keep]}

    def ranked(self, ids, need: int, prefer=None, prefer_need: int | None = None) -> list:
        """[(common prefix length, entry)] of the resident sessions sharing >= need leading tokens with ids (`prefer_need` for handle `prefer`),
        longest first; equal length: `prefer` first, then the oldest."""
        out = [(n, e) for e in self.resident if (n := common_prefix(e[1], ids)) >= (prefer_need if e[0] == prefer and prefer_need is not None else need)]
        out.sort(key=lambda x: (x[0], x[1][0] == prefer), reverse=True)
        return out

    def _remove(self, key):
        """Take one entry out of every index and off the byte ledger; its draft snapshot is unpinned. Returns the entry (None: there was none)."""
        e = self.entries.pop(key, None)
        if e is None:
            return None
        self._unlink(key)
        if e[2] is not None and self.last_draft is e[2]:
            self.last_draft = None                                     # the draft snapshot went with its entry: a stale hit must not keep it resident
        self.stale.discard(key)
        self.sigs.pop(key, None)
        self.marks.pop(key, None)
        self.reuse.pop(key, None)
        if self._cut(key[0]):
            self.off[key[0]] -= 1
            if self.off[key[0]] <= 0:
                del self.off[key[0]]
        self._release(key, e[1])
        return e

    def _put(self, key, snap, size: int, dsnap, sig=None, parent=None, spare=(), kids: int = 0) -> None:
        if size > self.budget * self.lone_slack:
            self.too_big += 1
            return
        parts = self.backend.shared_parts(snap)
        own, billed = size - sum(parts.values()), 0                      # fp4pool.SEG: shared segments are billed once, to the first entry that holds them
        if parts:
            self.parts[key] = parts
            for i, nb in parts.items():
                r = self.refs.setdefault(i, [0, nb])
                billed += nb if r[0] == 0 else 0
                r[0] += 1
        self.entries[key] = (snap, own, dsnap)
        self.evicted.pop(key, None)
        if kids:
            self.nchild[key] = kids                                      # restore before shrink() so chain order and child unlinking stay consistent
        if parent is not None and parent != key and parent in self.entries:
            self.parent[key] = parent
            self.nchild[parent] += 1
        if sig is not None:
            self.sigs[key] = sig
        if self._cut(key[0]):
            self.off[key[0]] += 1
        self.bytes += own + billed
        self.stored += 1
        self.shrink(self.budget, spare)

    def shrink(self, limit, spare=()) -> bool:
        """Evict snapshots (order: `_victim`) until at most `limit` bytes (a lone entry: lone_slack * limit) and `max_entries` entries are left.
        Keys in `spare` (and those `wanted` says a waiting request will restore) go last, the head reserve after them. True when something was dropped."""
        dropped = False
        cap = self.max_entries
        while self.entries:
            held = self._heads(limit)                             # one other entry left beside them counts as lone
            if not ((self.bytes > limit and not (len(self.entries) - len(held) <= 1 and self.bytes <= limit * self.lone_slack))
                    or (cap is not None and len(self.entries) > cap)):
                break
            key = self._victim(held)
            if key in spare:                                       # the caller's own (e.g. the snapshot it just restored): another one goes first
                key = next((k for k in self.entries if k not in spare and k not in held), key)
            if self.wanted is not None and self.wanted(key):      # a prefix a waiting request is about to restore: another one goes first
                key = next((k for k in self.entries if not self.wanted(k) and k not in spare and k not in held), key)
            self._evict(key)
            dropped = True
        return dropped

    def evict_one(self, wanted=None) -> bool:
        """Evict the least recently used snapshot that `wanted` (key -> bool) does not name, keeping the head reserve for last (as `shrink` does).
        False when there is none: a wanted snapshot never goes."""
        held = self._heads(self.budget)
        ok = lambda k: wanted is None or not wanted(k)
        key = next((k for k in self.entries if k not in held and ok(k)), None)
        if key is None:
            key = next((k for k in self.entries if ok(k)), None)
        if key is None:
            return False
        self._evict(key)
        return True

    def leaves(self) -> list:
        """snapshot entries with no live child extending them (nchild == 0): the tips of every resident chain"""
        return [e[0] for k, e in self.entries.items() if self.nchild.get(k, 0) == 0]

    def _evict(self, key) -> None:
        if self.on_evict is not None and key in self.entries:
            is_leaf = self.nchild.get(key, 0) == 0
            try:
                self.on_evict(key, self.entries[key][0], is_leaf)
            except TypeError:
                if is_leaf:
                    try:
                        self.on_evict(key, self.entries[key][0])
                    except Exception:                                  # noqa: BLE001
                        pass
            except Exception:                                          # noqa: BLE001
                pass
        self._remove(key)
        self.evicted[key] = key[0]                                      # remembered (bounded) so a later miss can say "evicted"
        if len(self.evicted) > self.EVICTED_KEEP:
            self.evicted.popitem(last=False)

    def _heads(self, limit) -> set:
        """the head reserve under `limit` bytes: the most restored short entries (equal count: the shortest)"""
        keep = self.HEAD_KEEP if self.max_entries is None else min(self.HEAD_KEEP, self.max_entries // 8)
        held, room = set(), limit / self.HEAD_SHARE
        top = min(self.HEAD_TOKENS, max((k[0] for k in self.entries), default=0) // self.HEAD_SHARE)   # short next to what could flush it
        for k in sorted((k for k in self.reuse if k[0] <= top and k in self.entries), key=lambda k: (-self.reuse[k], k[0])):
            size = self.entries[k][1] + sum(self.parts.get(k, {}).values())
            if len(held) < keep and size <= room:
                held.add(k)
                room -= size
        return held

    def _victim(self, held=()):
        """chain: a snapshot a longer one extends goes first (the newest of each conversation stays); clock: the oldest one not restored since the scan
        last passed it (passing clears the mark), never the newest; else (lru) the least recently used. `held` only when nothing else is left."""
        mode = os.environ.get(*self.evict_env).strip().lower() if self.evict_env else self.evict_mode
        cands = [k for k in self.entries if k not in held] or list(self.entries)
        if mode == "chain":
            vic = next((k for k in cands if self.nchild.get(k, 0) > 0), None)
            if vic is not None:
                return vic
        elif mode == "clock":
            newest = next(reversed(self.entries))
            for k in cands:
                if k != newest and not self.marks.pop(k, 0):
                    return k
        return cands[0]

    def _unlink(self, key) -> None:
        """An entry leaves: it stops counting as a child of its parent; its own children keep a dangling parent (harmless)."""
        p = self.parent.pop(key, None)
        if p is not None and self.nchild.get(p, 0) > 0:
            self.nchild[p] -= 1
            if self.nchild[p] <= 0:
                del self.nchild[p]
        self.nchild.pop(key, None)

    def _release(self, key, own: int) -> None:
        """Take an entry's bytes off the ledger: its private part, and each shared segment it was the last holder of."""
        self.bytes -= own
        for i in self.parts.pop(key, ()):
            r = self.refs[i]
            r[0] -= 1
            if r[0] == 0:
                self.bytes -= r[1]
                del self.refs[i]
