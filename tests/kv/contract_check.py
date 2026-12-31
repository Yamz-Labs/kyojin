"""Test-side checker for the RawSlotStore contract (O(1) rewind, zero re-encode)."""
from __future__ import annotations

from typing import Any

from kyojin_core.kv.contract import RawSlotStore


def _slab_len(slab: Any) -> int | None:
    n = getattr(slab, "n", None)
    if isinstance(n, int):
        return n
    try:
        return len(slab)
    except TypeError:
        return None


def _slab_capacity(slab: Any) -> int | None:
    cap = getattr(slab, "capacity", None)
    if isinstance(cap, int):
        return cap
    return None


def _slab_backing(slab: Any) -> Any:
    for attr in ("buf", "buffer", "codes", "data"):
        val = getattr(slab, attr, None)
        if val is not None:
            return val
    return None


def assert_no_reencode_rewind(store: RawSlotStore, slot: int, keep: int) -> None:
    """Assert that `store.rewind(slot, keep)` does not encode and preserves capacity.

    Detects encode invocations both via an optional `encode_count` int attribute and by
    temporarily guarding a callable `_enc` method (matching `PackedSlots._enc`).
    """
    before = store.raw_get(slot)
    before_len = _slab_len(before) if before is not None else None
    before_cap = _slab_capacity(before) if before is not None else None
    before_buf = _slab_backing(before) if before is not None else None

    enc_before = getattr(store, "encode_count", None)
    had_enc_attr = hasattr(store, "_enc") and callable(getattr(store, "_enc"))
    orig_enc = getattr(store, "_enc") if had_enc_attr else None
    enc_calls = 0

    if had_enc_attr:
        def _forbidden_enc(*args: Any, **kwargs: Any) -> Any:
            nonlocal enc_calls
            enc_calls += 1
            raise AssertionError(
                f"rewind(slot={slot}, keep={keep}) unexpectedly invoked _enc"
            )

        setattr(store, "_enc", _forbidden_enc)

    try:
        store.rewind(slot, keep)
    finally:
        if had_enc_attr:
            setattr(store, "_enc", orig_enc)

    if enc_calls:
        raise AssertionError(
            f"rewind(slot={slot}, keep={keep}) invoked _enc {enc_calls} time(s)"
        )

    enc_after = getattr(store, "encode_count", None)
    if isinstance(enc_before, int) and isinstance(enc_after, int) and enc_after != enc_before:
        raise AssertionError(
            f"rewind(slot={slot}, keep={keep}) increased encode_count "
            f"from {enc_before} to {enc_after}"
        )

    after = store.raw_get(slot)
    if before is None:
        assert after is None, f"expected empty slot {slot} to stay None after rewind"
        return

    if keep <= 0:
        assert after is None, f"expected slot {slot} to be cleared when keep={keep}"
        return

    assert after is not None, f"expected slot {slot} to remain populated for keep={keep}"

    after_len = _slab_len(after)
    if before_len is not None and after_len is not None:
        expected_len = min(before_len, keep)
        assert after_len == expected_len, (
            f"expected logical len {expected_len} after rewind, got {after_len}"
        )

    after_cap = _slab_capacity(after)
    if before_cap is not None and after_cap is not None:
        assert after_cap >= before_cap, (
            f"rewind shrank buffer capacity from {before_cap} to {after_cap}"
        )

    after_buf = _slab_backing(after)
    if before_buf is not None and after_buf is not None:
        assert after_buf is before_buf, (
            "rewind replaced the underlying backing buffer instead of slicing logically"
        )
