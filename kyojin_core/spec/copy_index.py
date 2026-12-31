# SPDX-License-Identifier: MIT
"""CopyIndex: the one backend-agnostic copy-context index (numpy), shared by every drafter and controller.

Rule ported from GSQ-RCO-fork (MIT, github.com/8-momo-8/GSQ-RCO-fork): src/runtime/speculative/prompt_lookup.hpp
@ 4d81909a and the CopyGate @ 5b58d311; implementation here is original (numpy).

It replaces the three per-backend n-gram indexes (NgramIndex in policy, LookupIndex in lookup_mix, and the ad-hoc
dict inside PromptLookupDrafter). Tokens live in a numpy int64 array; for each key width the index keeps a 64-bit
rolling hash -> latest occurrence and a previous-occurrence chain. A hit is always verified against the tokens, so
hash collisions only cost a hop in the chain.

Copy rule (the Loom PromptLookup rule, GSQ-RCO-fork 4d81909a/5b58d311, MIT reference, no code copied):
  * a copy is a continuation copied from an earlier occurrence of the current suffix when the matched context is at
    least `min_match` tokens (K) and the continuation is at least `min_draft` tokens (M);
  * otherwise the head drafter drafts (`find()` returns [] so the caller falls through to its head / plain step);
  * a request's first speculative step copies nothing (the controller gates that; CopyDrafter also honors it);
  * checkpoint at divergence: `checkpoint(start, proposed, accepted)` records where the source continues when a
    copy kept at least half of its proposals (start + accepted); near that checkpoint a shorter match
    (`resume_min`, 5 tokens) may rejoin copied text after an edit. A copy that kept fewer than half clears it.
    The window is `resume_back` tokens before the checkpoint to `resume_window` after.
"""
from __future__ import annotations

import numpy as np

_MASK64 = 0xFFFFFFFFFFFFFFFF
_A = 0x9E3779B97F4A7C15          # Fibonacci / golden-ratio odd multiplier (wrap modulo 2^64)
_UA = np.uint64(_A)


def _as_tokens(ids) -> np.ndarray:
    if isinstance(ids, np.ndarray):
        return ids.astype(np.int64, copy=True)
    return np.asarray(list(ids) if not isinstance(ids, (list, tuple)) else ids, dtype=np.int64)


def _hash_windows(ids: np.ndarray, n: int) -> np.ndarray:
    """hash of every n-token window that has a continuation: windows ids[p:p+n], p = 0 .. len(ids)-n-1."""
    L = len(ids)
    M = L - n
    if M <= 0:
        return np.empty(0, dtype=np.uint64)
    vals = (ids + 1).astype(np.uint64)
    with np.errstate(over="ignore"):
        h = np.zeros(M, dtype=np.uint64)
        for j in range(n):
            h = h * _UA + vals[j:j + M]
    return h


class CopyIndex:
    """One numpy index over committed tokens for all copy/lookup drafters.

    ngrams: key widths, longest first (e.g. (16,), (4,3), (3,2)).
    min_match / min_draft: the gufo K / M gate for `find()` and `match_info()` (K=12 greedy by default).
    """

    kKeyTokens = 3
    kMinMatch = 12
    kSampledMinMatch = 24
    kMaxMatch = 64
    kMaxCandidates = 16
    kResumeMinMatch = 5
    kResumeWindow = 512
    kResumeBack = 8
    CARRY_ON = 0.8                   # a copied token after an accepted copied token (orders a draft tree's rows, never checked)

    def __init__(self, ngrams=(3,), *, min_match=kMinMatch, min_draft=1, max_match=kMaxMatch,
                 chain=kMaxCandidates, suffix_cap=kMaxMatch, resume_min=kResumeMinMatch,
                 resume_window=kResumeWindow, resume_back=kResumeBack):
        if isinstance(ngrams, int):
            ngrams = (ngrams,)
        self.ngrams = tuple(sorted({int(n) for n in ngrams if int(n) > 0}, reverse=True))
        self.min_match, self.min_draft = int(min_match), int(min_draft)
        self.max_match, self.chain, self.suffix_cap = int(max_match), int(chain), int(suffix_cap)
        self.resume_min, self.resume_window, self.resume_back = int(resume_min), int(resume_window), int(resume_back)
        self._ibuf = np.empty(0, dtype=np.int64)          # capacity buffer (doubling): a push is O(new tokens), not O(context)
        self._n = 0
        self._pbuf = {n: np.empty(0, dtype=np.int32) for n in self.ngrams}
        self._latest = {n: {} for n in self.ngrams}       # hash -> newest continuation start e
        self._prev = {n: self._pbuf[n][:0] for n in self.ngrams}   # e -> previous occurrence of the same hash (-1); views of _pbuf
        self._hit = None                                  # (e, n) of the last match(), for witness_len()
        self.resume = -1                                  # source index where the last mostly-accepted copy continues

    @property
    def ids(self):
        return self._ibuf[:self._n]

    @ids.setter
    def ids(self, arr):
        self._ibuf, self._n = arr, len(arr)

    def _grow(self, newL):
        """capacity for newL tokens (doubling); the views in _prev follow the new buffers."""
        if newL > len(self._ibuf):
            cap = max(newL, 2 * len(self._ibuf), 64)
            nb = np.empty(cap, dtype=np.int64)
            nb[:self._n] = self._ibuf[:self._n]
            self._ibuf = nb
            for n in self.ngrams:
                pb = np.empty(cap, dtype=np.int32)
                m = min(len(self._prev[n]), self._n)
                pb[:m] = self._prev[n][:m]
                self._pbuf[n] = pb

    def __len__(self):
        return self._n

    @property
    def size(self):
        return len(self.ids)

    # ---- build / update
    def _rebuild(self):
        ids, L = self.ids, len(self.ids)
        self._latest, self._prev = {}, {}
        self._pbuf = {}
        for n in self.ngrams:
            prev = np.full(L, -1, dtype=np.int32)
            keys = _hash_windows(ids, n)
            M = len(keys)
            if M > 0:
                order = np.argsort(keys, kind="stable")
                sk = keys[order]
                if M > 1:
                    same_prev = np.empty(M, dtype=bool)
                    same_prev[0] = False
                    same_prev[1:] = sk[1:] == sk[:-1]
                    if same_prev.any():
                        pos = np.flatnonzero(same_prev)
                        prev[order[pos] + n] = order[pos - 1] + n
                    last = np.empty(M, dtype=bool)
                    last[:-1] = sk[:-1] != sk[1:]
                    last[-1] = True
                else:
                    last = np.ones(1, dtype=bool)
                latest = dict(zip(sk[last].tolist(), (order[last] + n).tolist()))
            else:
                latest = {}
            self._latest[n] = latest
            self._pbuf[n] = prev
            self._prev[n] = prev
        self._hit = None

    def reset(self, ids):
        self.ids = _as_tokens(ids)
        self._rebuild()
        self.resume = -1

    def _hash_window(self, p, n):
        h = 0
        for x in self.ids[p:p + n]:
            h = (h * _A + int(x) + 1) & _MASK64
        return h

    def _hash_suffix(self, n):
        return self._hash_window(len(self.ids) - n, n)

    def push(self, toks):
        arr = _as_tokens(toks)
        if arr.size == 0:
            return
        oldL = self._n
        newL = oldL + arr.size
        self._hit = None
        if oldL == 0 or arr.size > 64 or not self._latest:
            self.ids = np.concatenate([self.ids, arr])
            self._rebuild()
            return
        self._grow(newL)
        self._ibuf[oldL:newL] = arr
        self._n = newL
        for n in self.ngrams:
            prev = self._pbuf[n]
            prev[oldL:newL] = -1
            latest = self._latest[n]
            for e in range(max(oldL, n), newL):
                key = self._hash_window(e - n, n)
                p = latest.get(key, -1)
                prev[e] = p
                latest[key] = e
            self._prev[n] = prev[:newL]

    def truncate(self, keep):
        """index of ids[:keep], same as a fresh reset(ids[:keep]) (the dropped end positions are undone newest first)."""
        keep = max(0, int(keep))
        L = len(self.ids)
        if keep >= L:
            self._hit = None
            return
        self._hit = None
        if keep == 0:
            self._n = 0
            self._latest = {n: {} for n in self.ngrams}
            self._prev = {n: self._pbuf[n][:0] for n in self.ngrams}
            self.resume = -1
            return
        for e in range(L - 1, keep - 1, -1):
            for n in self.ngrams:
                if e >= n:
                    key = self._hash_window(e - n, n)
                    latest = self._latest[n]
                    if latest.get(key) == e:
                        p = int(self._prev[n][e])
                        if p >= 0:
                            latest[key] = p
                        else:
                            latest.pop(key, None)
        self._n = keep
        for n in self.ngrams:
            self._prev[n] = self._pbuf[n][:keep]
        if self.resume >= keep:
            self.resume = -1

    def rebase(self, ids, cached):
        """index of ids (same as reset(ids)), keeping the index over the shared first `cached` tokens."""
        arr = _as_tokens(ids)
        cached = max(0, min(int(cached), len(arr)))
        if cached <= 0 or len(self.ids) < cached or not np.array_equal(self.ids[:cached], arr[:cached]):
            self.reset(arr)
            return
        self.truncate(cached)
        self.push(arr[cached:])

    def checkpoint(self, start, proposed, accepted):
        """divergence checkpoint (gufo PromptLookup::Observe): the source continuation point `start + accepted`
        of a copy that kept at least half of its `proposed` tokens; otherwise no short-match resume point."""
        proposed, accepted = int(proposed), int(accepted)
        if proposed <= 0 or 2 * accepted < proposed:
            self.resume = -1
        else:
            self.resume = int(start) + accepted
        return self.resume

    observe = checkpoint

    # ---- matching
    def _exact_key(self, e, n, suffix):
        return e >= n and e < len(self.ids) and np.array_equal(self.ids[e - n:e], suffix)

    def _back_len(self, e, n, L, cap):
        """true matched context length of the occurrence whose continuation starts at e (exact n-gram + backward)."""
        m = n
        ids = self.ids
        while m < cap and e - m - 1 >= 0 and int(ids[e - m - 1]) == int(ids[L - 1 - m]):
            m += 1
        return m

    def _prev_exact(self, e, n):
        """previous occurrence (continuation start) of the exact n-gram whose continuation starts at e."""
        if e < n or e >= len(self.ids):
            return -1
        ids, needle = self.ids, self.ids[e - n:e]
        p = int(self._prev[n][e]) if e < len(self._prev[n]) else -1
        hops = 0
        while p >= n and hops < self.chain:
            if np.array_equal(ids[p - n:p], needle):
                return p
            p = int(self._prev[n][p])
            hops += 1
        return -1

    def _resumes(self, e):
        return self.resume >= 0 and e + self.resume_back >= self.resume and e <= self.resume + self.resume_window

    def match(self, depth, cap=32, chain=64):
        """LookupMix contract: (continuation <= depth, true matched context length) for the best earlier occurrence.
        Longer key widths tried first; the first width with a hit wins; within a width, the first occurrence matching
        >= 16 tokens wins, else the longest (ties: newest). ([], 0) when none."""
        if depth <= 0:
            return [], 0
        self._hit = None
        ids, L = self.ids, len(self.ids)
        for n in self.ngrams:
            if L < n:
                continue
            suffix = ids[L - n:L]
            key = self._hash_suffix(n)
            e, best_e, best_m, hops = self._latest[n].get(key, -1), -1, 0, 0
            while e >= 0 and hops < chain:
                if self._exact_key(e, n, suffix):
                    m = self._back_len(e, n, L, cap)
                    if m > best_m:
                        best_e, best_m = e, m
                        if m >= 16:
                            break
                hops += 1
                e = int(self._prev[n][e]) if 0 <= e < len(self._prev[n]) else -1
            if best_e >= 0:
                self._hit = (best_e, n)
                return ids[best_e:best_e + depth].tolist(), best_m
        return [], 0

    def branches(self, depth, most=4):
        """[(continuation <= depth, a probability per token)] of the earlier occurrences of the current suffix that continue with different tokens,
        at the longest key width that has a hit: each occurrence votes for its first token with its matched context"""
        ids, L = self.ids, len(self.ids)
        for n in self.ngrams:
            if depth <= 0 or L < n + 1:
                continue
            suffix, votes, cont = ids[L - n:L], {}, {}
            e = self._latest[n].get(self._hash_suffix(n), -1)
            for _ in range(self.chain):
                if e < 0:
                    break
                if self._exact_key(e, n, suffix):
                    m, t = self._back_len(e, n, L, self.suffix_cap), int(ids[e])
                    votes[t] = votes.get(t, 0) + m
                    if m > cont.get(t, (0, 0))[0]:
                        cont[t] = (m, e)
                e = int(self._prev[n][e]) if e < len(self._prev[n]) else -1
            if votes:
                all_ = sum(votes.values())
                best = sorted(votes, key=lambda t: -votes[t])[:most]
                spans = [(ids[cont[t][1]:cont[t][1] + depth].tolist(), votes[t] / all_) for t in best]
                return [(s, [p] + [self.CARRY_ON] * (len(s) - 1)) for s, p in spans]
        return []

    def witness_len(self, cont):
        """after match(): leading tokens of its continuation that the previous occurrence of the matched n-gram
        also continues with (a templated row repeats its constant part and changes its values)."""
        if self._hit is None:
            return len(cont)
        e, n = self._hit
        w = self._prev_exact(e, n)
        if w < 0:
            return len(cont)
        ids, a = self.ids, 0
        while a < len(cont) and w + a < len(ids) and int(ids[w + a]) == int(cont[a]):
            a += 1
        return a

    def match_info(self, k, cmin=0, chain=None, min_match=None, allow_resume=True):
        """SpecController contract: (draft, age, suffix) for the best earlier occurrence of the current suffix,
        continuation <= k tokens cut to the witness occurrence (cmin); age = committed distance from the source
        continuation start to the current end; suffix = true matched context length (n-gram + backward, capped).
        A candidate must match >= min_match tokens, or >= resume_min when its source is near the last divergence
        checkpoint. None when none."""
        if k <= 0:
            return None
        ids, L = self.ids, len(self.ids)
        chain = self.chain if chain is None else int(chain)
        km = self.min_match if min_match is None else int(min_match)
        for n in self.ngrams:
            if L < n + 1:
                continue
            suffix = ids[L - n:L]
            key = self._hash_suffix(n)
            e, best, hops = self._latest[n].get(key, -1), None, 0
            while e >= 0 and hops < chain:
                if self._exact_key(e, n, suffix):
                    m = self._back_len(e, n, L, self.suffix_cap)
                    allowed = m >= km or (allow_resume and self._resumes(e) and m >= self.resume_min)
                    if allowed and (best is None or m > best[1]):
                        best = (e, m)
                    if m >= self.suffix_cap:
                        break
                hops += 1
                e = int(self._prev[n][e]) if 0 <= e < len(self._prev[n]) else -1
            if best is None:
                continue
            e, m = best
            draft = ids[e:e + k].tolist()
            if cmin > 0:
                w = self._prev_exact(e, n)
                if w >= 0:
                    a = 0
                    while a < len(draft) and w + a < L and int(ids[w + a]) == draft[a]:
                        a += 1
                    if a < len(draft):
                        draft = draft[:a] if a >= cmin else []
            return draft, L - e, m
        return None

    def find(self, depth, min_match=None, min_draft=None, chain=None, cmin=0):
        """gufo rule continuation: the copied span up to depth when the matched context is >= K and a continuation
        of >= M tokens is available; [] otherwise (the caller falls through to its head / plain step)."""
        if depth <= 0:
            return []
        km = self.min_match if min_match is None else int(min_match)
        md = self.min_draft if min_draft is None else int(min_draft)
        mi = self.match_info(depth, cmin, chain=chain, min_match=km)
        if not mi:
            return []
        draft, _, _ = mi
        return list(draft) if draft and len(draft) >= max(1, md) else []

    def snapshot(self):
        """state fingerprint for tests / equality of two indexes built by different paths."""
        return (self.ids.copy(), {n: dict(d) for n, d in self._latest.items()},
                {n: p.copy() for n, p in self._prev.items()}, self.resume)

    def same_state(self, other):
        if not isinstance(other, CopyIndex) or self.ngrams != other.ngrams or len(self.ids) != len(other.ids):
            return False
        if not np.array_equal(self.ids, other.ids):
            return False
        for n in self.ngrams:
            if self._latest.get(n) != other._latest.get(n):
                return False
            pa, pb = self._prev.get(n), other._prev.get(n)
            if pa is None or pb is None or not np.array_equal(pa, pb):
                return False
        return True
