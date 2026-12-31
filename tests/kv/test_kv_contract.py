from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from kyojin_core.kv import contract as C
from tests.kv.contract_check import assert_no_reencode_rewind


_CONTRACT_PATH = Path(__file__).resolve().parents[2] / "kyojin_core" / "kv" / "contract.py"
_FORBIDDEN_IMPORTS = {"torch", "mlx", "numpy"}


@dataclass
class _Slab:
    data: list[Any]
    n: int

    @property
    def capacity(self) -> int:
        return len(self.data)


class _RefKVPool:
    """Minimal in-memory reference KVPool obeying O(1) rewind & zero-reencode invariants."""

    def __init__(self, n_slots: int, max_rows: int = 1024) -> None:
        self._slots: list[_Slab | None] = [None] * n_slots
        self._caps = C.KVPoolCaps(paged=False, packed=True, light_rewind=True, max_rows=max_rows)
        self.encode_count = 0

    @property
    def caps(self) -> C.KVPoolCaps:
        return self._caps

    def _enc(self, value: list[Any]) -> _Slab:
        self.encode_count += 1
        return _Slab(data=list(value), n=len(value))

    def __setitem__(self, slot: int, value: list[Any]) -> None:
        self._slots[slot] = self._enc(value)

    def raw_get(self, slot: int) -> _Slab | None:
        return self._slots[slot]

    def raw_set(self, slot: int, value: _Slab | None) -> None:
        self._slots[slot] = value

    def rewind(self, slot: int, keep: int) -> None:
        slab = self._slots[slot]
        if slab is None:
            return
        keep = min(keep, slab.n)
        if keep <= 0:
            self._slots[slot] = None
            return
        # Logical truncation only: reuse backing list, no copy, no encode.
        self._slots[slot] = _Slab(data=slab.data, n=keep)

    def snapshot_light(self) -> dict[str, Any]:
        return {
            "lens": [None if s is None else s.n for s in self._slots],
            "buf_ids": [None if s is None else id(s.data) for s in self._slots],
        }

    def rewind_light(self, snap: dict[str, Any], keep: int) -> bool:
        lens = snap["lens"]
        for i, prev_n in enumerate(lens):
            if prev_n is None:
                self._slots[i] = None
            else:
                self.rewind(i, min(prev_n, keep))
        return True


class _BuggyEncOnRewindStore(_RefKVPool):
    """Buggy store mimicking pre-e12fe36c0 rewind that re-encodes via __setitem__."""

    def rewind(self, slot: int, keep: int) -> None:
        slab = self._slots[slot]
        if slab is None:
            return
        keep = min(keep, slab.n)
        if keep <= 0:
            self._slots[slot] = None
            return
        self[slot] = slab.data[:keep]  # bug: invokes _enc


class _BuggyCounterOnlyStore(_RefKVPool):
    """Buggy store that increments encode_count without calling _enc."""

    def rewind(self, slot: int, keep: int) -> None:
        self.encode_count += 1
        super().rewind(slot, keep)


class _BuggyBufferReplaceStore(_RefKVPool):
    """Buggy store that allocates a new backing buffer on rewind."""

    def rewind(self, slot: int, keep: int) -> None:
        slab = self._slots[slot]
        if slab is None:
            return
        keep = min(keep, slab.n)
        if keep <= 0:
            self._slots[slot] = None
            return
        self._slots[slot] = _Slab(data=list(slab.data[:keep]), n=keep)


def test_contract_has_zero_framework_imports():
    tree = ast.parse(_CONTRACT_PATH.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
    assert imported_roots.isdisjoint(_FORBIDDEN_IMPORTS), (
        f"forbidden imports found in contract.py: {imported_roots & _FORBIDDEN_IMPORTS}"
    )


def test_reference_pool_protocol_and_o1_rewind():
    pool = _RefKVPool(n_slots=2, max_rows=128)
    assert isinstance(pool, C.RawSlotStore)
    assert isinstance(pool, C.KVPool)
    assert pool.caps == C.KVPoolCaps(paged=False, packed=True, light_rewind=True, max_rows=128)

    # Dense write encodes once.
    pool[0] = [10, 20, 30, 40, 50]
    assert pool.encode_count == 1
    raw_before = pool.raw_get(0)
    assert raw_before is not None and raw_before.n == 5 and raw_before.capacity == 5

    # raw_set moves a slab without re-encoding.
    pool.raw_set(1, raw_before)
    assert pool.encode_count == 1
    assert pool.raw_get(1) is raw_before

    # Light snapshot records metadata only (no full-slab clone).
    snap = pool.snapshot_light()
    assert snap["lens"] == [5, 5]
    assert snap["buf_ids"] == [id(raw_before.data), id(raw_before.data)]

    # O(1) rewind preserves capacity & backing buffer with zero encodes.
    assert_no_reencode_rewind(pool, 0, 3)
    raw_after = pool.raw_get(0)
    assert raw_after is not None
    assert raw_after.n == 3
    assert raw_after.capacity == 5
    assert raw_after.data is raw_before.data
    assert pool.encode_count == 1

    # rewind_light restores/truncates without re-encode or buffer clone.
    assert pool.rewind_light(snap, 2) is True
    assert pool.encode_count == 1
    assert pool.raw_get(0) is not None and pool.raw_get(0).n == 2
    assert pool.raw_get(1) is not None and pool.raw_get(1).n == 2
    assert pool.raw_get(0).data is raw_before.data

    # keep <= 0 clears slot without encoding.
    assert_no_reencode_rewind(pool, 0, 0)
    assert pool.raw_get(0) is None
    assert pool.encode_count == 1


def test_assert_no_reencode_rewind_catches_enc_call():
    store = _BuggyEncOnRewindStore(n_slots=1)
    store[0] = [1, 2, 3, 4]
    with pytest.raises(AssertionError, match="_enc"):
        assert_no_reencode_rewind(store, 0, 2)


def test_assert_no_reencode_rewind_catches_encode_count_bump():
    store = _BuggyCounterOnlyStore(n_slots=1)
    store[0] = [1, 2, 3, 4]
    with pytest.raises(AssertionError, match="encode_count"):
        assert_no_reencode_rewind(store, 0, 2)


def test_assert_no_reencode_rewind_catches_buffer_reallocation():
    store = _BuggyBufferReplaceStore(n_slots=1)
    store[0] = [1, 2, 3, 4]
    with pytest.raises(AssertionError, match="capacity|backing buffer"):
        assert_no_reencode_rewind(store, 0, 2)
