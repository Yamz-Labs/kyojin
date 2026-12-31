# SPDX-License-Identifier: MIT
"""MLX primitives on a stepper state: the arrays a snapshot holds and their bytes, the empty state of a lane, the
greedy pick, the concat of tap rows and the prefill namespace of a snapshot.

No mlx is imported at module import time.
"""
from __future__ import annotations

import sys

from kyojin_core.graph.token_guard import token_argmax
from kyojin_core import arrays
from kyojin_core.backends.mlx_runtime import load_mlx_core
from kyojin_core.engine.lanes import StepperLane
from kyojin_core.engine.runtime_iface import get_runtime


def _rows(rows):
    """the tap rows of several pieces as one block"""
    return load_mlx_core().concatenate(rows, axis=0) if len(rows) > 1 else rows[0]


def mx_argmax(logits) -> int:
    return int(token_argmax(logits[-1]).item())


def _pc_ns() -> str:
    """Namespace of prefix snapshots: a state read by a CED prefill (engine/ced.py) holds approximate decoder-half rows, so it is never reused by an exact
    prefill nor by one with another CED tail (and the reverse). Read per call: the CED switch and tail are runtime flags."""
    try:
        from kyojin_core.engine import ced
    except Exception:                                                  # noqa: BLE001
        return "exact"
    return ced.signature()


def _snap_parts(snap, tail=None) -> dict:
    """{id: nbytes} of the unique MLX arrays a Stepper snapshot (and a tap_tail) holds ({} for fake/non-MLX snapshots)."""
    mx = sys.modules.get("mlx.core")
    if mx is None or not hasattr(mx, "array"):  # duck: a stub mlx.core (CPU tests) has no array type: nothing to measure
        return {}
    return {id(a): int(a.nbytes) for _, a in arrays.leaves((snap, tail), get_runtime("mlx").owns_array, skip=("attn", "w", "spec", "rowmap"))}


class _Lane(StepperLane):
    def fresh(self):
        """the empty state (the prefix reuse found nothing)"""
        _fresh_state(self.st)
        self.fed, self.fed_ns, self.tt, self.disk_pending = [], _pc_ns(), None, None


def _fresh_state(st):
    """a lane's state back to empty (new objects in graph order: the shared-cache layer counter of MlaDsaState needs the order of Executor.__init__)"""
    from kyojin_core.backends import mlx_batch_decode as _BD
    _BD.flush_lane(st)
    ex = st.ex
    if ex is None:
        return
    for v in (ex.state or {}).values():      # the compiled rounds that ran these states (graph_decode_ops: `over`) keep the dicts until they move to other lanes:
        if isinstance(v, dict):              # emptied, they hold no buffer. A snapshot has dicts of its own
            v.clear()
    st._cuts, st._cuts_of, st._mark = (), None, None
    ex.state = {k: (ex.new_state(k, spec) if ex.new_state else None) for k, spec in ex.g.states.items()}
    st.n = 0
