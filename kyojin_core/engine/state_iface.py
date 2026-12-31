# SPDX-License-Identifier: MIT
"""Neutral interface the disk KV tier (engine/kv_disk_adapters.py) drives: what a draft head and a solo decoder declare about their state,
so the adapters call attributes that always exist instead of probing for them. Defaults live here; the implementing classes (draft heads
in spec/heads, decoders in spec/graph_spec) inherit them and override what they support. Zero framework imports."""
from __future__ import annotations


class DraftDiskState:
    """draft head <-> disk tier contract. disk_dumpable=True: the head keeps its layer state in `m.state` (a dict of slot states), its prefix
    marks in `_marks` ({pos: (ids, h)}), a committed length `mv`, a `depth`, a device `dev`, and implements clone_from / can_reuse_prefix_exact /
    _h_at, so the disk tier can dump it at a prompt mark and rebuild it through clone_from. Every other head decodes without speculation
    after a restore."""
    disk_dumpable = False
    # host park only (a disk checkpoint does not carry it): (prefix) -> a tensor tree of the head state at len(prefix), None = it cannot;
    park_dump = None
    park_load = None         # (payload, ids, n) -> bool: that state back, cut to n <= the dumped length
    # what the batch engine reads off a head. None = "not declared" (read as `x is None`; the same reading GraphSpec makes), so a head
    # that implements one just defines the method.
    slot_head = False        # True (SlotHead): keeps its layer state in `m` and a `pending` queue, so it lives in a batch lane slot
    can_reuse_prefix = None  # (ids, cached) -> bool: the head can continue from a cached prefix
    reuse_prefix = None      # (ids, cached) -> bool: continue from a cached prefix; undeclared: the head restarts from the prompt's tokens
    reuse_refusal = None     # (ids, cached) -> text: why reuse_prefix / can_reuse_prefix said no
    cold_start = False       # True: reset, it can join a prompt at any row (rows it never read are masked), so a prefix hit needs no kept context
    mark_prefix = None       # (pos, h_last): keep a prefix snapshot at a prompt mark
    needs_taps = False       # True: the drafter reads the target's tap rows (feed)
    head = None              # the draft head (DraftHeadIface) it drives; None = headless (copy / lookup)

    def head_kv_bytes(self) -> int:
        """bytes its own KV grows per token (VRAM fit of a slot head before it is cloned); the default holds none"""
        return 0

    def clone_from(self, src, ids, cached) -> bool:
        """copy another slot's head state for the first `cached` rows; the default (no state to copy) refuses"""
        return False

    def reserve_rows(self, need) -> None:
        """arm the head's KV for `need` rows (BatchGraphEngine slot arming); the default holds none"""
        return None

    def resync(self, ids, pos: int) -> None:
        """drop stale tap context before feeding taps starting at `pos`; default is a no-op"""
        return None

    def prompt_state(self):
        """{q, ...} the drafter's resumable prompt state at its committed point; None = it keeps none (default)"""
        return None

    def continues(self, ids) -> int:
        """the longest prefix of `ids` its live state can continue from (reuse_prefix), 0 = none: the caller resets it (default)"""
        return 0

    def prompt_restore(self, snap) -> int:
        """resume at a prompt_state; returns the prompt length it covers (0 = nothing resumable: every tap row is fed)"""
        return 0


class SlotHead(DraftDiskState):
    """a head the batch engine runs per lane slot (the PackMTPDrafter contract): `m` (its layer state / executor), pending(), ext,
    can_reuse_prefix(ids, cached), reuse_prefix, clone_from, depth"""
    slot_head = True
    needs_taps = True


class DraftHeadIface:
    """what the engines read of a draft head without asking: class defaults, overridden by the heads that have the feature"""
    use_depth_gate = False             # no confidence head: the per-request RateDepth gate picks the depth
    window = 0                         # tap rows the head keeps (0 = none: no compiled draft region to warm)
    _c_draft = None                    # the compiled draft program, once built
    # what ContextDrafter (spec/heads/context_drafter) reads of a head with a position-indexed context
    drafter_name = "head"
    dump_ctx = None                    # (st, n) -> tensor tree of the context rows before n (None: it cannot leave the device store)
    load_ctx = None                    # (st, tree): that tree into st, everything else dropped
    depth = None                       # drafts per round (None: the engine's own)
    bound_kind = None                  # the bind kind the head reports itself (None: the binder's)
    taps = ()                          # target graph outputs the head reads, where it knows them
    draft_more = None                  # (st, chain, n): more steps of the chain draft_conf left open (None: it drafts the whole block)
    draft_conf_many = None             # (sts, anchors, poss, depth): N sessions in one pass
    cut = None                         # (confidences) -> the number of leading drafts its fixed-depth rule keeps (None: all of them)

    def warm(self, n_taps: int, depth: int) -> None:
        """trace the draft before the first request (Engine.warmup)"""
        st = self.new_state()
        for _ in range(2):
            self.draft(st, 1, 0, min(depth, self.block - 1))

    def grow(self, st, rows: int) -> None:
        """room for `rows` context rows; a head with fixed rings has nothing to do"""

    def kv_bytes_per_token(self) -> int:
        """bytes per position of the head's own KV (0: it holds none); heads with a KV override it"""
        return 0

    def kv_rows(self) -> int:
        """positions the head's own KV holds now (0: none)"""
        return 0


class DecoderDiskState:
    """solo decoder (GraphSpec / PlainDecode) <-> disk tier contract: disk_drafter() is the draft head the decoder drives, None when it
    drives none (a plain decoder)."""

    def disk_drafter(self):
        return None

    # what the batch engine reads off a session's decoder; a plain decoder keeps the defaults (it drives no draft head)
    drafts = False           # True (GraphSpec): drives a draft head `dr`, resume()s a lane, warms / freezes its cost table
    dr = None
    taps = ()
    vram_off = False
    _hb = 0
    cold_n = 0
    _cold_said = False
    acc = drafted = vrounds = 0
    pstats = None
    spec_cost_source = None
    reserve_floor = None     # rows the static KV is sized for at least; None = the decoder keeps no such floor
