# SPDX-License-Identifier: MIT
from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_mla_dsa import MlaDsaCache
from kyojin_core.engine.state_kinds import MlaDsa
from kyojin_core.ext.mlx import fp4pack, fp4pool as _FP
from kyojin_core.kv.contract import KVPoolCaps, RawSlotStore
from tests.kv.contract_check import assert_no_reencode_rewind


def _make_on_grid(rows: int = 8, dim: int = 32, dtype=mx.float16) -> mx.array:
    x = mx.random.normal((1, rows, dim)).astype(dtype)
    codes, scales = fp4pack.pack(x, _FP.PackedSlots.BLOCK, _FP.PackedSlots.E4M3)
    y = fp4pack.unpack(codes, scales, _FP.PackedSlots.BLOCK, _FP.PackedSlots.E4M3, dtype)
    mx.eval(y)
    return y


def _make_off_grid(rows: int = 8, dim: int = 32, dtype=mx.float16) -> mx.array:
    # Prime fractions guarantee values do not land on the fp4 grid.
    base = mx.arange(1, 1 + rows * dim, dtype=mx.float32).reshape(1, rows, dim)
    y = (base / 13.0).astype(dtype)
    mx.eval(y)
    return y


def test_packed_slots_implements_raw_slot_store():
    for cls in (_FP.PackedSlots, _FP.PoolSlots, _FP.KeySlots):
        slots = cls([None])
        assert isinstance(slots, RawSlotStore)


def test_packed_slots_no_reencode_rewind_packed_and_dense():
    dense = _make_off_grid(rows=8, dim=32)
    on_grid = _make_on_grid(rows=8, dim=32)

    slots = _FP.PackedSlots([dense, on_grid])
    assert isinstance(slots, RawSlotStore)

    # Slot 0 stays dense mx.array; slot 1 is packed _Pk.
    raw_dense_before = slots.raw_get(0)
    raw_pk_before = slots.raw_get(1)
    assert isinstance(raw_dense_before, mx.array)
    assert isinstance(raw_pk_before, _FP._Pk)
    assert raw_dense_before.shape == (1, 8, 32)
    assert raw_pk_before.n == 8

    orig_codes = raw_pk_before.codes
    orig_scales = raw_pk_before.scales
    orig_cap = orig_codes.shape[1]

    # O(1) zero-reencode rewind on the dense mx.array slab.
    assert_no_reencode_rewind(slots, 0, 5)
    raw_dense_after = slots.raw_get(0)
    assert isinstance(raw_dense_after, mx.array)
    assert raw_dense_after.shape == (1, 5, 32)
    assert mx.array_equal(raw_dense_after, dense[:, :5]).item()

    # O(1) zero-reencode rewind on the packed _Pk slab preserves codes/scales & capacity.
    assert_no_reencode_rewind(slots, 1, 3)
    raw_pk_after = slots.raw_get(1)
    assert isinstance(raw_pk_after, _FP._Pk)
    assert raw_pk_after.n == 3
    assert raw_pk_after.codes is orig_codes
    assert raw_pk_after.scales is orig_scales
    assert raw_pk_after.codes.shape[1] == orig_cap

    # raw_set bypasses _enc when moving raw slabs.
    slots.append(None)
    orig_enc = slots._enc

    def _forbid_enc(*args, **kwargs):
        raise AssertionError("_enc must not be called by raw_set")

    slots._enc = _forbid_enc
    try:
        slots.raw_set(2, raw_pk_after)
        assert slots.raw_get(2) is raw_pk_after
        slots.raw_set(2, raw_dense_after)
        assert slots.raw_get(2) is raw_dense_after
    finally:
        slots._enc = orig_enc

    # keep <= 0 clears both dense and packed slots without invoking _enc.
    assert_no_reencode_rewind(slots, 0, 0)
    assert_no_reencode_rewind(slots, 1, 0)
    assert slots.raw_get(0) is None
    assert slots.raw_get(1) is None


def test_mla_dsa_rewind_slots_uses_packed_slots_rewind():
    on_grid = _make_on_grid(rows=6, dim=32)
    slots = _FP.PoolSlots([on_grid, None])
    buffers = [on_grid, None]
    orig_codes = slots.raw_get(0).codes

    MlaDsaCache._rewind_slots(slots, buffers, 0, 2)
    raw = slots.raw_get(0)
    assert isinstance(raw, _FP._Pk)
    assert raw.n == 2
    assert raw.codes is orig_codes
    assert buffers[0] is None

    MlaDsaCache._rewind_slots(slots, buffers, 1, 2)
    assert slots.raw_get(1) is None
    assert buffers[1] is None


def test_mla_dsa_state_kind_caps():
    assert MlaDsa.caps == KVPoolCaps(paged=False, packed=True, light_rewind=True)
