"""Framework-neutral KV pool & raw slot contract (zero torch / mlx / numpy imports).

Captures the universal O(1) rewind and zero-reencode invariants proven on DS4.1 (`e12fe36c0`):
- `raw_get(slot)` / `raw_set(slot, value)` bypass any dense encoder (`_enc`) when moving an
  already-stored slab.
- `rewind(slot, keep)` truncates a slot's logical row count in O(1) while preserving the
  underlying buffer capacity so the next append writes in place without reallocation.
- `snapshot_light()` / `rewind_light(snap, keep)` record and restore lightweight metadata
  without cloning full slab buffers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class KVPoolCaps:
    """Static capabilities reported by a KV pool implementation."""

    paged: bool = False
    packed: bool = False
    light_rewind: bool = False
    max_rows: int | None = None


@runtime_checkable
class RawSlotStore(Protocol):
    """Per-slot raw slab store that never re-encodes on rewind or raw writes."""

    def raw_get(self, slot: int) -> Any:
        """Return the raw stored slab for `slot` without decoding or re-encoding."""
        ...

    def raw_set(self, slot: int, value: Any) -> None:
        """Write an already-stored slab directly into `slot` without invoking encode."""
        ...

    def rewind(self, slot: int, keep: int) -> None:
        """Truncate `slot` logically to at most `keep` rows in O(1), keeping capacity."""
        ...


@runtime_checkable
class KVPool(RawSlotStore, Protocol):
    """Framework-neutral KV pool with lightweight snapshot/rewind."""

    @property
    def caps(self) -> KVPoolCaps:
        """Return immutable capability descriptor for this pool."""
        ...

    def snapshot_light(self) -> Any:
        """Capture a lightweight metadata snapshot without cloning full slabs."""
        ...

    def rewind_light(self, snap: Any, keep: int) -> bool:
        """Rewind pool state to `snap` truncated to `keep` rows without full-slab clones."""
        ...
