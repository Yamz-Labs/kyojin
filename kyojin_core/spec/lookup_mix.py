"""Drafter composition: a model head (MTP, block head, ...) + prompt lookup (n-gram continuation of the prompt / the text so far).

    dr = LookupMixDrafter(head)            # head: any GraphSpec drafter (reset / push / feed / propose / state, optional prefill_chunk / reserve / warmup)
    GraphSpec(ex, dr, dr.tap_names, depth=dr.depth)

Per round: look the last tokens up in the text so far (longest n-gram first, the match is then extended backwards to its true length). A match of >= min_match
tokens with >= min_draft continuation tokens is a copy: draft up to `max_depth` of it (padded to the verify bucket so the captured verify graph has ONE long row
count). Otherwise the head drafts as before (depth of the head, the head is not asked on a copy round: its backlog of fed rows is committed in one pass at the
next head round). Greedy verify is unchanged, so the text is the target's greedy text whatever the drafter proposes.

Env: KYOJIN_SPEC_LOOKUP=1 set by hand asks for this mix where no measured controller drives the head; unset, the controller's own copies
(spec/policy) are the only lookup; 0 = no copies at all. KYOJIN_SPEC_LOOKUP_MIN_MATCH (4). Depth 7, min draft 4, long verify rows depth + 1."""
from __future__ import annotations

import os
from types import SimpleNamespace

from kyojin_core import settings
from kyojin_core.engine.state_iface import DraftDiskState
from kyojin_core.spec.policy import policy_enabled
from .copy_index import CopyIndex


def mix_asked() -> bool:
    """the every-round mix of this module: only for a KYOJIN_SPEC_LOOKUP set on by hand. The default of the setting (kyojin_core/settings.py) is the
    copy source of the measured controller, spec/policy.policy_config"""
    return bool(os.environ.get("KYOJIN_SPEC_LOOKUP", "").strip()) and settings.get("KYOJIN_SPEC_LOOKUP")


def mix_replaces(head) -> bool:
    """the mix drafts in place of `head` alone: asked for, and no measured controller drives the head (it owns the copies then)"""
    return mix_asked() and not (callable(getattr(type(head), "propose_conf", None)) and policy_enabled())


def _ienv(name, dflt):
    v = os.environ.get(name, "").strip()
    return int(v) if v else dflt


class LookupMixDrafter(DraftDiskState):
    def __init__(self, head=None, max_depth=None, min_match=None, min_draft=None, rows=None, ngrams=None):
        self.head = head
        self.needs_taps = bool(getattr(head, "needs_taps", False))      # the head's rows (a lookup-only mix reads the tokens alone)
        self.hdepth = int(getattr(head, "depth", 0)) if head is not None else 0
        self.depth = int(max_depth or 7)     # GraphSpec depth: longest draft
        self.depth = max(self.depth, self.hdepth)
        self.min_match = int(min_match or _ienv("KYOJIN_SPEC_LOOKUP_MIN_MATCH", 16 if head is not None else 4))   # V1 mix: a head drafts unless the lookup matches >= 16 tokens (a 4-token match copies the wrong values on code / JSON)
        self.min_draft = int(min_draft or 4)
        self.long_rows = int(rows or self.depth + 1)
        self.cmin = 3 if head is not None else 0       # V1 cmin: copy only what the two latest occurrences agree on, and only if >= cmin tokens are left (0 = off)
        # with a head the lookup only counts from min_match tokens (V1: the order-16 gram, O(1) per round whatever the context): index that gram alone
        self.ix = CopyIndex(ngrams if ngrams is not None else ((self.min_match,) if head is not None else (4, 3)),
                            min_match=self.min_match, min_draft=self.min_draft)
        self.name = "mix" if head is not None else "lookup"
        self.state = head.state if head is not None else SimpleNamespace(n_ctx=0)
        self.n_lookup = self.n_head = self.n_none = 0
        self.verify_rows = tuple(sorted({1, self.hdepth + 1, self.long_rows})) if head is not None else tuple(range(1, self.depth + 2))

    def __getattr__(self, k):                       # needs_taps, tap_names, prefill_chunk, reserve, warmup ... of the head (only when the head has them)
        h = self.__dict__.get("head")
        if k.startswith("__") or h is None or not hasattr(h, k):
            raise AttributeError(k)
        return getattr(h, k)

    def reset(self, ids):
        self.ix.reset(ids)
        if self.head is not None:
            self.head.reset(ids)

    def reuse_prefix(self, ids, cached):
        """the head's reuse (when there is one), then the lookup index of ids rebased on the shared prefix (not rebuilt over the whole prompt)"""
        if self.head is not None and not self.head.reuse_prefix(ids, cached):
            return False
        self.ix.rebase(ids, cached)
        return True

    def push(self, toks):
        self.ix.push(toks)
        if self.head is not None:
            self.head.push(toks)

    def feed(self, taps):
        if self.head is not None:
            self.head.feed(taps)

    def propose(self, k):
        if k <= 0:
            return []
        if self.head is None or k >= self.long_rows - 1:
            ng, m = self.ix.match(min(k, self.long_rows - 1))
            floor = self.min_draft
            if m >= self.min_match and self.cmin > 0:
                a = self.ix.witness_len(ng)
                if a < len(ng):
                    ng = ng[:a] if a >= self.cmin else []
                    floor = min(floor, self.cmin)                      # a cut draft needs only cmin tokens (V1)
                    if self.head is not None and len(ng) <= self.hdepth:
                        ng = []                                        # the head's own bucket verifies as many rows: never pad a short cut draft to the long bucket
            if m >= self.min_match and len(ng) >= floor and ng:
                self.n_lookup += 1
                if self.head is not None and len(ng) < self.long_rows - 1:
                    ng = ng + [ng[-1]] * (self.long_rows - 1 - len(ng))    # pad to the long bucket (one captured verify graph); a wrong pad is just rejected
                return ng
        if self.head is None:
            self.n_none += 1
            return []
        self.n_head += 1
        return self.head.propose(min(k, self.hdepth) if self.hdepth else k)

    def stats(self):
        return dict(lookup_rounds=self.n_lookup, head_rounds=self.n_head)


def make_drafter(head):
    """head + prompt lookup when the mix is asked for, else the head alone. A head the measured controller drives (propose_conf + KYOJIN_SPEC_POLICY on)
    is returned as is: the controller owns the n-gram copy mode (V1 16/7/cmin 3), while the mix would set verify_rows, which disarms the controller
    (RTX Q27 1K: LOOKUP=1 -14 % prose / -22 % code, tau 3.66 -> 2.91 = policy off)"""
    return LookupMixDrafter(head) if mix_replaces(head) else head
