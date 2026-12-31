"""Drafters = plugins of the one round loop. A drafter proposes up to `depth` tokens for one request from its token history; it never touches the target model.

ONE Drafter contract (this module is the single source of truth; every backend implements it):
  required      reset(ids) / push(toks) / propose(depth) -> token ids; class attrs name, needs_taps (default False)
  optional      feed(taps, pos0=None) when needs_taps (target features of committed rows),
                prefill_chunk(taps, pos0), reserve(n), can_reuse_prefix / reuse_prefix / clone_from (batch prefix reuse),
                bound_kind / tap_names (set by the binder),
                tree_sources(depth) -> ([(token, probability)] per position of the last draft, [(tokens, probabilities)]) (spec/tree.py)
  confidence    BlockConf (propose_conf(k) / extend_conf(n) + _block_conf()) for block heads with per-draft probabilities;
                measured-depth policy (spec/policy.SpecController) uses it when propose_conf exists
  batching      batch_propose(drafters, depth) classmethod hook on position-slot heads
  implementers  CopyDrafter (spec/copy_index.CopyIndex), the MTP layer drafters (spec/heads/paired_mtp.py),
                FixedDepthDrafter, ContextDrafter (spec/heads/context_drafter.py: block packs, DFlash2, rnn and
                mHC DSpark heads)

  CopyDrafter: the one weight-free copy-context drafter, backed by spec.copy_index.CopyIndex (numpy); default ngrams (3, else 2) for lookup-only,
    or copy_only=True for a pack without a draft head (the controller owns the CopyIndex and copies only when the copy pays).
"""
from types import SimpleNamespace
from typing import Callable, List, Sequence

from kyojin_core.engine.state_iface import DraftDiskState
from .copy_index import CopyIndex


class Drafter(DraftDiskState):
    name = "none"
    needs_taps = False
    catch_up_rows = ()                              # row counts of the pieces a tap backlog is read in, for the warm-up

    def reset(self, ids: Sequence[int]):            # called with prompt ids when the request starts
        pass

    def push(self, toks: Sequence[int]):            # emitted tokens (accepted drafts + the target's token)
        pass

    def propose(self, depth: int) -> List[int]:
        return []


class BlockConf(Drafter):
    """confidence extension of the one Drafter contract: a head that drafts its whole block in one pass, for the measured-depth policy (spec/policy.SpecController):
    propose_conf(k) drafts the block, keeps it and returns its first k drafts with their confidences; extend_conf(n) serves the next n of
    the same block (no device work), then what an open chain still gives (_block_more). The drafter gives _block_conf(k) -> (at least k drafts
    where the block has them, their confidences) and keeps self.ids / self.stats."""

    def _block_conf(self, k: int):
        raise NotImplementedError

    def _block_more(self, n: int):
        """n more (drafts, confidences) of a chain _block_conf left open; a head that drafts its whole block has none"""
        return [], []

    def propose_conf(self, k: int):
        self._blk = ([], [])
        if k <= 0 or not self.ids:
            return [], []
        self._blk = self._block_conf(int(k))
        self._at = min(int(k), len(self._blk[0]))
        self.stats["calls"] += 1
        self.stats["drafted"] += self._at
        return self._blk[0][:self._at], self._blk[1][:self._at]

    def extend_conf(self, n: int):
        t, p = getattr(self, "_blk", ([], []))
        a = self._at if t else 0
        b = min(len(t), a + max(0, int(n)))
        self._at = b
        if t and a == b and n > 0:
            more = self._block_more(int(n))
            self.stats["drafted"] += len(more[0])
            return more
        self.stats["drafted"] += b - a
        return t[a:b], p[a:b]


class CopyDrafter(Drafter):
    name = "lookup"
    copy_only = False
    needs_taps = False                               # token-only: no head KV, the copy index reads the tokens (never dropped for missing taps)

    def __init__(self, ngrams=(3, 2), copy_only=False, min_match=1, min_draft=1):
        """lookup-only (default): any exact 3/2-gram match of the prompt lookup rule (min_match=1; no K=12 gate,
        that gate belongs to the measured copy-only/controller path which passes its own min_match),
        else the gufo K/M gate when the caller opts into a threshold."""
        self.copy_only = bool(copy_only)
        self.name = "copy" if self.copy_only else "lookup"
        self.ngrams = tuple(ngrams)
        self.min_match, self.min_draft = int(min_match), int(min_draft)
        self.ids: List[int] = []
        self.ix = None if (self.copy_only or not self.ngrams) else CopyIndex(self.ngrams, min_match=self.min_match, min_draft=self.min_draft)
        self.state = SimpleNamespace(n_ctx=0)          # GraphSpec head-drafter surface (taps=[])
        self._started = False                          # first speculative step copies nothing (prompt lookup rule)

    def reset(self, ids):
        self.ids = [int(t) for t in ids]
        self._started = False
        if self.ix is not None:
            self.ix.reset(self.ids)

    def push(self, toks):
        toks = [int(t) for t in toks]
        self.ids.extend(toks)
        if self.ix is not None:
            self.ix.push(toks)

    def feed(self, taps, *_args):
        pass

    def propose(self, depth):
        if depth <= 0 or self.ix is None:
            return []
        if not self._started:
            self._started = True
            return []
        return self.ix.find(int(depth))

    def tree_sources(self, depth):
        """the other continuations of the copied context (spec/tree.widen)"""
        return [], (self.ix.branches(depth) if self.ix is not None else [])
