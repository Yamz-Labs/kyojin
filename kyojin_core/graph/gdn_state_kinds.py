# SPDX-License-Identifier: MIT
"""Neutral speculative-decoding state kinds of the hybrid (GDN / GQA) slots: pure torch state, no kernel; registered on import."""
from __future__ import annotations

from kyojin_core.graph import gdn_ops as _G
from kyojin_core.spec import kda_rec
from kyojin_core.spec.state_iface import ArrayKind, ArrayRows, StateKind, StaticKV as _StaticKV, register as _register_kind

_LATE = kda_rec.LATE


def _is_tensor(v):
    return hasattr(v, "new_zeros")


class CatKV(ArrayRows):
    """attn_gqa state {kk, vv}: [n_kv, N, hd] grown by torch.cat (never written in place)"""
    name, ROWS = "cat_kv", {"kk": 1, "vv": 1}
    PREFIX = "generic"                                            # refs (state_iface._REF_KINDS): the tensors are replaced, never mutated
    snapshot, restore, reset = StateKind.snapshot, StateKind.restore, StateKind.reset

    def matches(self, state):
        return isinstance(state, dict) and "kk" in state and "vv" in state and "n" not in state and "_kvfmt" not in state

class GdnRecurrent(ArrayKind):
    """gdn state {conv, rec}. Unarmed: the served delta-rule kernel keeps only the final state of the call -> snapshot copies, restore + replay of the kept rows.
    Armed (arm_states(states, R) before the first call / capture): rec [1, R, ...] and a wide conv_state hold the served kernels' per-row history of a verify call
    (in_verify(), 1 < T <= R): the call leaves the all-rows state live, rewind(keep < T) = rec[:, 0] := rec[:, keep] + the conv window of the first keep rows
    (two device copies per layer, no replay, no host sync)"""
    name = "gdn_recurrent"
    PREFIX = "generic"                                            # inplace (state_iface._INPLACE_KINDS): owned clones of conv / rec

    def matches(self, state):
        return isinstance(state, dict) and "rec" in state and "conv" in state

    @staticmethod
    def _armed(state):
        return int(state.get("_hist", 0)) > 1                    # set by the CUDA gdn block when it allocated / widened the history buffers

    def arm(self, state, rows):
        spec = state.get("spec")
        spec = spec if isinstance(spec, dict) else {}
        if not (self.matches(state) or (spec.get("kind") == "recurrent" and "conv_k" in spec)):
            return False
        rows = int(rows)
        if rows <= 1:
            return True
        if "rec" in state:                                       # allocated by an earlier (prefill) call: widen, keep the live state
            if "_K" not in state:
                return False                                     # not the CUDA gdn layout: leave it to replay
            R = max(rows, int(state.get("_hist", 1)))
            if state["rec"].shape[1] < R:
                kda_rec.store_now(state)
                K = int(state["_K"])
                c0, r0 = state["conv"], state["rec"]
                c = c0.new_zeros((c0.shape[0], c0.shape[1], _G.gdn_conv_width(K, R)))
                c[:, :, :K].copy_(c0[:, :, :K])
                r = r0.new_zeros((r0.shape[0], R, *r0.shape[2:]))
                r[:, 0].copy_(r0[:, 0])
                state["conv"], state["rec"], state["_hist"] = c, r, R
            state["_R"] = R
            return True
        if "hist" in state or "S" in state:
            return False                                         # KdaRecurrent (TorchRef/ROCm) layout: leave it to KdaRecurrent.arm()
        state["_R"] = max(rows, int(state.get("_R", 1)))         # not allocated yet: the gdn block allocates the history buffers
        return True

    def live_part(self, state):
        if "_K" not in state:                                    # not the CUDA gdn layout: one shape (its records are KdaRecurrent's)
            return {}
        return {"conv": (..., slice(0, int(state["_K"]))), "rec": (slice(None), slice(0, 1))}      # the conv window and rec row 0

    def seated(self, state):
        state["_R"] = state["_hist"] = int(state["rec"].shape[1])

    def snapshot(self, state):                                   # unarmed: the served kernels update conv / rec in place: the snapshot owns copies
        if self._armed(state):
            return {"_armed": True}                              # armed: the history buffers ARE the snapshot (O(1))
        kda_rec.settle(state)
        return {k: v for k, v in super().snapshot(state).items() if k not in _LATE}

    def restore(self, state, snap):
        """an armed slot's snapshot is the marker {'_armed': True} (no copies): nothing to restore from, so refuse rather than drop the
        state (the default dict restore would clear the slot to the marker). A copy snapshot is written back IN PLACE (captured CUDA
        graphs keep pointing at the live buffers; the snapshot stays intact for a later restore)."""
        if not isinstance(snap, dict) or snap.get("_armed") or "rec" not in snap or "conv" not in snap:
            raise RuntimeError("gdn restore: an armed slot (per-row verify history) has no restorable snapshot; rewind in place "
                               "(rewind_states) or snapshot before arm_states")
        late = {k: state.pop(k) for k in _LATE if k in state}       # captured graphs point at these buffers too: kept, empty
        super().restore(state, snap)
        state.update(late)
        kda_rec.forget(state)

    def rewind(self, state, snap, keep):
        return self.rewind_rows(state, snap, keep, int(state.get("_hT", 0)) if self._armed(state) else 0)

    def rewind_rows(self, state, snap, keep, rows):
        if not self._armed(state) or not snap.get("_armed"):
            return False
        if rows <= 1 or keep >= rows:                            # nothing rejected (or a 1-row call): the live state is already right
            if rows <= 1 and keep > 1:
                raise RuntimeError("gdn rewind after a non-history call: the verify pass did not run under spec.state_iface.verify_pass()")
            return True
        K = int(state["_K"])
        cv, rec = state["conv"], state["rec"]
        p = cv.shape[-1] - rows + keep                          # end-aligned history: inputs of rows [0, keep) end at column p
        cv[:, :, :K].copy_(cv[:, :, p - K:p])
        rec[:, 0].copy_(rec[:, keep])
        return True

    def reset(self, state):
        if "rec" not in state:
            return False
        state["conv"].zero_(); state["rec"].zero_(); state["_hT"] = 0
        kda_rec.forget(state)
        return True

class StaticKV(_StaticKV):
    """static attn_gqa state {kk, vv, n}: rewind = move n back (an SWA ring only within its slack: state_iface.StaticKV); reset keeps the
    buffers (graph addresses), length 0"""

_register_kind(GdnRecurrent())
_register_kind(CatKV())
_register_kind(StaticKV())
