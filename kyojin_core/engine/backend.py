# SPDX-License-Identifier: MIT
"""The Backend protocol: what an engine adapter (torch BatchGraphEngine, MLX MlxEngine / Wave) answers; every DECISION lives in engine/.
No framework import. Three parts:
  Kernels     forward calls (decode / prefill / mixed / verify / draft / sample): existing ops, not restated here.
  StateOps    the per-lane state: alloc | snapshot | restore | fork_by_ref | rewind | erase | dump | load | nbytes. B=1 is the same call.
  MemoryPlan  the measured numbers the arithmetic of engine/kv_budget needs (row / fixed / snapshot bytes, free bytes, cleanup).
`Caps` replaces `if backend is X` branches. `PoolState` is the StateOps of a graph.sessions.SessionPool, shared by torch and MLX.
`missing(obj, names)` lists what an object lacks of a protocol (the conformance tests and engine start-up use it)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class Caps:
    """capabilities the common code branches on (a flag, never a backend name)"""
    rewinds_in_place: bool = False      # rewind(lane, n) moves a row counter back (AppendKV); False: only a restored mark can go back
    needs_marks: bool = False           # recurrent / ring state: a cut must be snapshotted when passed (engine/marks)
    fork_by_ref: bool = True            # fork shares rows (copy-on-write or immutable slice) instead of copying
    taps_grain: int = 1                 # rows between two drafter taps the forward can return
    spec_rows_cap: int = 0              # widest verify (rows per lane); 0 = unbounded
    pipelined_plain: bool = False       # plain decode can run ahead of the host (a stretch of ticks without a sync)


@runtime_checkable
class StateOps(Protocol):
    caps: Caps

    def alloc(self) -> int: ...                                             # a fresh empty lane (raises when none is free)
    def erase(self, lane: int) -> None: ...                                 # release the lane and everything it holds
    def snapshot(self, lane: int, n: int) -> Any: ...                       # handle on the state after n rows (immutable or owned by the handle)
    def restore(self, lane: int, handle: Any, n: int) -> int: ...           # lane state := handle; -> rows now held
    def fork_by_ref(self, src: int, dst: int, ids: list, fed: list) -> int: ...  # dst starts from src's longest usable prefix of ids -> rows shared
    def rewind(self, lane: int, ids: list, fed: list) -> int: ...           # cut the lane back to the longest common prefix (or a mark) -> rows kept
    def dump(self, lane: int) -> Any: ...                                   # lane state as a disk-tier payload
    def load(self, lane: int, payload: Any, n: int) -> int: ...             # payload into the lane -> rows held
    def nbytes(self, handle: Any) -> int: ...                               # bytes a snapshot / payload holds


@runtime_checkable
class MemoryPlan(Protocol):
    def row_bytes(self) -> float: ...                                       # marginal bytes of one cached row of one lane
    def fixed_bytes(self) -> float: ...                                     # per-lane bytes that do not grow with rows (recurrent state, ring)
    def snapshot_bytes(self, n: int) -> float: ...                          # bytes a snapshot after n rows holds
    def free_bytes(self) -> int | None: ...                                 # device bytes free now (None: unknown)
    def cleanup(self) -> None: ...                                          # empty the allocator caches / gc


STATE_OPS = ("alloc", "erase", "snapshot", "restore", "fork_by_ref", "rewind", "dump", "load", "nbytes")
MEMORY_PLAN = ("row_bytes", "fixed_bytes", "snapshot_bytes", "free_bytes", "cleanup")


def missing(obj, names=STATE_OPS) -> list:
    """names (STATE_OPS or MEMORY_PLAN) that `obj` does not provide (empty = conforms)"""
    return [n for n in names if not callable(getattr(obj, n, None))]


class PoolState:
    """StateOps over a graph.sessions.SessionPool (torch and MLX share it): the pool's own calls under the protocol names.
    snapshot / restore / dump / load go through the PrefixCache backend of the engine (`snaps`: snapshot / restore / nbytes of an entry) and the kv_disk tier (`disk`: dump / load)."""

    def __init__(self, pool, caps: Caps | None = None, snaps=None, disk=None):
        self.pool, self.snaps, self.disk = pool, snaps, disk
        self.caps = caps or Caps(rewinds_in_place=True)

    def alloc(self) -> int:
        return self.pool.open()

    def erase(self, lane: int) -> None:
        self.pool.close(lane)

    def fork_by_ref(self, src: int, dst: int, ids: list, fed: list) -> int:
        return self.pool.clone_prefix(src, dst, ids, fed)

    def rewind(self, lane: int, ids: list, fed: list) -> int:
        return self.pool.reuse_prefix(lane, ids, fed)

    def snapshot(self, lane: int, n: int):
        if self.snaps is None:
            raise NotImplementedError("no snapshot backend")
        return self.snaps.snapshot(self.pool.sess[lane])

    def restore(self, lane: int, handle, n: int) -> int:
        if self.snaps is None:
            raise NotImplementedError("no snapshot backend")
        self.snaps.restore(handle)
        return n

    def dump(self, lane: int):
        if self.disk is None:
            raise NotImplementedError("no disk tier")
        return self.disk.dump(lane)

    def load(self, lane: int, payload, n: int) -> int:
        if self.disk is None:
            raise NotImplementedError("no disk tier")
        return self.disk.load(lane, payload, n)

    def nbytes(self, handle) -> int:
        return self.snaps.nbytes(handle) if self.snaps is not None else 0
