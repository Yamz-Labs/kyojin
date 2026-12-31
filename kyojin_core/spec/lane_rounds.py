# SPDX-License-Identifier: MIT
"""The K-lane speculative round's policy and the lane steppers' spec / plain switch, for any backend whose lanes are steppers
(st.rebuild / st.drafter / st.aux / st.ex): depth, the per-K break-even gate, the lanes' drafts. No array library here."""
from __future__ import annotations

from collections.abc import Sequence

from kyojin_core._env import spec_env_on
from kyojin_core.engine.lanes import shared_class_hook, tokens_left
from kyojin_core.spec.adapt import PolicyDepth
from kyojin_core.spec.drafters import Drafter
from kyojin_core.spec.head_ops import sure


def batch_spec_depth(engine) -> int:
    """the K-lane rounds' draft depth: the head's own fixed depth (spec_depth_fixed) when the engine has one, else spec_depth. spec_depth
    is the measured controller's cap for the K=1 rounds (it picks 0..cap each round); a batch round has no controller and drafts its full
    depth on every lane, so the cap made each lane verify 1 + 7 rows (q35 Mac 8 lanes, MTP depth 3 head: 56 drafts for ~18 tokens a round)"""
    fixed = int(engine.spec_depth_fixed or 0)
    return max(0, fixed if fixed > 0 else int(engine.spec_depth or 0))


_NO_DRAFT = Drafter()                 # a lane without a drafter rides the verify step with its own token (run_batch pushes into this no-op)
_FIXED = PolicyDepth()                # the lanes' depth is lane_drafts' (fixed): run_batch's depth update is a no-op


def lane_drafts(dec, depths: int | Sequence[int], length=None):
    """-> (the drafts of the lanes `dec` this round: up to min(depth_i, tokens left) each. `depths` may be one int for all lanes or a sequence
    with one depth per lane. Lanes whose drafters share a class hook batch_propose
    (BlockDraftHead DFlash / DFlash2 / DSpark packs: one block pass for every lane, the head's weights and the output head read once, one host
    read) draft together; the others (no shared hook, or a hook that declines: no shared head) propose one by one.
    fused = True when the one-pass hook drafted them.
    length = the round's BatchLength (with an int depth): a one-pass hook that gives probabilities drafts up to length.cap and the depth x lanes
    rows are shared out by confidence (BatchLength.share)."""
    if isinstance(depths, int):
        ds = [depths] * len(dec)
    else:
        ds = list(depths)
    want = [min(int(d), tokens_left(ln.s)) if (ln.dr is not None and d > 0) else 0 for ln, d in zip(dec, ds)]
    drafts = [[] for _ in dec]
    live = [i for i, w in enumerate(want) if w > 0]
    left = [tokens_left(dec[i].s) for i in live] if length is not None else []
    res, fused = propose_all([dec[i].dr for i in live], [want[i] for i in live], length, depths, left)
    for i, d in zip(live, res):
        drafts[i] = d
    return drafts, fused


def propose_all(drs: list, want: list, length=None, depth=0, left: Sequence[int] = ()) -> tuple:
    """-> (want[i] drafts of each drafter, True when one pass of their class hook batch_propose drafted them all).
    length = the round's BatchLength (with its int depth and the tokens left of each drafter's request): when the pass gives probabilities it
    drafts up to length.cap and the depth x lanes rows are shared out by confidence (BatchLength.share), want[i] no longer being the limit.
    A drafter with a fixed rule of its own (has_fixed_rule) keeps it: the batched pass then drafts exactly what propose(want[i]) would."""
    if len(drs) > 1:
        bp = shared_class_hook(drs, "batch_propose", same_type=True)
        if bp is not None:
            fixed = all(getattr(d, "has_fixed_rule", False) for d in drs)
            if fixed:
                length = None
            res = bp(drs, max(want) if length is None else length.cap(depth, len(drs)))
            if res is not None:
                got = [sure(res[0][j], res[1][j] if len(res) > 1 else None) for j in range(len(drs))]
                keep = want
                if length is not None and len(res) > 1:
                    keep = length.share([list(p)[:n] for (_, p), n in zip(got, left)], depth)
                if fixed:
                    return [d.fixed_rule(list(toks), p, k) for d, (toks, p), k in zip(drs, got, keep)], True
                return [list(toks)[:k] for (toks, _), k in zip(got, keep)], True
    return [list(d.propose(w)) for d, w in zip(drs, want)], False


def _new_lane_stepper(engine, spec: bool = False):
    st = engine._arm_ablation(engine.st.rebuild())
    if spec and st.drafter is not None:    # batch spec: keeps the drafter rebuild made for it + the taps (aux / capture)
        st.spec_depth = 0                                     # (the lane loop drafts, never the stepper)
        return st
    st.drafter, st.spec_depth, st.aux = None, 0, ()          # plain decode: no taps, no drafter
    st.ex.capture, st.ex.captured = set(), {}
    return st


def _lane_plain(st) -> None:
    """a spec lane's plain round (its drafter dropped, or a copy lane without a copy to verify): take its stepper's drafter + taps off so the
    batched round compiles (decode_plan.lane_ok wants neither) and runs the pipelined program; _lane_spec puts them back before the lane
    speculates / prefills again"""
    if st._spec_cfg is not None or not (st.aux or st.drafter is not None):
        return
    ex = st.ex
    st._spec_cfg = (st.drafter, st.spec_depth, st.aux, ex.capture, ex.captured)
    st.drafter, st.spec_depth, st.aux = None, 0, ()
    ex.capture, ex.captured = set(), {}


def _lane_spec(st) -> None:
    cfg = st._spec_cfg
    if cfg is None:
        return
    st._spec_cfg = None
    st.drafter, st.spec_depth, st.aux = cfg[0], cfg[1], cfg[2]
    st.ex.capture, st.ex.captured = cfg[3], cfg[4]


def _lane_tail(ln):
    """the lane's tap tail when it ends at the last fed position (what a snapshot of ln.fed may carry), else None"""
    tt = ln.tt
    return tt if (ln.spec and tt is not None and tt[0] + tt[2] == len(ln.fed)) else None


def batch_spec_on(engine) -> bool:
    """Speculative decode inside the batch lanes (the one batch path whenever spec can run). Every lane owns the drafter its stepper factory
    builds (st.rebuild), reads its prompt with the drafter taps (st.aux) and keeps them in its tap tail (saved with its snapshots); a decode round
    drafts per lane, verifies the rows of every lane in ONE pass (same R = 1 + depth for all lanes, shorter draft lists padded) and rewinds each
    lane to what it accepted. Greedy only (engine.greedy_pick); a round with a sampled lane decodes plain and the drafters of that round's lanes
    stop (counted batch_spec_dropped). Needs the K=1 spec prerequisites: a bound drafter, spec_depth > 0, KYOJIN_SPEC on. Copy-only drafters
    too: their lanes copy through their own controller."""
    return (engine.drafter is not None and int(engine.spec_depth or 0) > 0 and engine.pick is engine.greedy_pick and spec_env_on())
