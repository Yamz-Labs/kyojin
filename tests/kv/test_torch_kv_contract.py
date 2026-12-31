# SPDX-License-Identifier: MIT
"""Pure-Python / mock-friendly contract tests for Torch/CUDA/ROCm KV caches in kyojin_core/kv/.

Runs even when `torch` is not installed by stubbing the minimal `torch` surface needed to import
`qc_static` and `tq_static` and verifying `KVPoolCaps` and O(1) zero-reencode rewind invariants.
"""
from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from kyojin_core.backends import caps as backend_caps
from kyojin_core.kv import contract as C
from tests.kv.contract_check import assert_no_reencode_rewind
from kyojin_core.kv import mla_q8
from kyojin_core.spec import state_iface


_KV_DIR = Path(__file__).resolve().parents[2] / "kyojin_core" / "kv"


def _make_stub_torch() -> types.ModuleType:
    stub = types.ModuleType("torch")
    stub.int32 = "int32"
    stub.int64 = "int64"
    stub.int8 = "int8"
    stub.uint32 = "uint32"
    stub.float16 = "float16"
    stub.float32 = "float32"
    stub.is_tensor = lambda obj: False
    stub.device = lambda dev: types.SimpleNamespace(type="cpu")
    return stub


def _load_with_stub_torch(module_name: str, monkeypatch: pytest.MonkeyPatch):
    """Import `module_name` using real `torch` if available, else a minimal stub."""
    saved_kinds = list(state_iface.KINDS)
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            monkeypatch.setitem(sys.modules, "torch", _make_stub_torch())
    for mod in (module_name, "kyojin_core.kv.tq_torch", "kyojin_core.kv.kvwin"):
        if mod in sys.modules:
            monkeypatch.delitem(sys.modules, mod, raising=False)
    mod = importlib.import_module(module_name)
    yield mod
    state_iface.KINDS[:] = saved_kinds


@pytest.fixture
def qc_mod(monkeypatch: pytest.MonkeyPatch):
    yield from _load_with_stub_torch("kyojin_core.kv.qc_static", monkeypatch)


@pytest.fixture
def tq_mod(monkeypatch: pytest.MonkeyPatch):
    yield from _load_with_stub_torch("kyojin_core.kv.tq_static", monkeypatch)


class _FakeBuf:
    """Minimal buffer object with stable identity and capacity for rewind checks."""

    def __init__(self, cap: int, tag: str) -> None:
        self.capacity = cap
        self.tag = tag
        self.shape = (1, cap, 32)


class _DictStateSlotStore:
    """Thin RawSlotStore adapter over a dict-based KV state + StateKind."""

    def __init__(self, kind: state_iface.StateKind, state: dict[str, Any]) -> None:
        self._kind = kind
        self._slots: list[dict[str, Any] | None] = [state]
        self._snaps: list[dict[str, Any] | None] = [kind.snapshot(state)]
        self.encode_count = 0

    def _enc(self, value: Any) -> Any:
        self.encode_count += 1
        raise AssertionError("_enc must never be called on raw_get/raw_set/rewind")

    def raw_get(self, slot: int) -> Any:
        s = self._slots[slot]
        if s is None:
            return None
        # Expose the primary backing buffer as `buf` for contract.assert_no_reencode_rewind.
        primary = s.get("kk") if "kk" in s else s.get("tq_kw")
        return types.SimpleNamespace(n=s["n"], capacity=primary.capacity, buf=primary)

    def raw_set(self, slot: int, value: Any) -> None:
        self._slots[slot] = value

    def rewind(self, slot: int, keep: int) -> None:
        s = self._slots[slot]
        if s is None:
            return
        if keep <= 0:
            self._kind.reset(s)
            self._slots[slot] = None
            return
        assert self._kind.rewind(s, {"n": 0}, keep) is True


def test_mla_q8_caps_and_lazy_torch_import():
    assert mla_q8.KV_CAPS == C.KVPoolCaps(paged=False, packed=True, light_rewind=True)
    # mla_q8 must keep its optional torch import guarded with try/except ImportError.
    tree = ast.parse((_KV_DIR / "mla_q8.py").read_text(encoding="utf-8"))
    top_level_imports = {
        node.names[0].name
        for node in tree.body
        if isinstance(node, ast.Import)
    }
    assert "torch" not in top_level_imports


def test_qc_static_caps_and_no_shadow(qc_mod):
    expected = C.KVPoolCaps(paged=True, packed=True, light_rewind=True)
    assert qc_mod.KV_CAPS == expected
    assert qc_mod.PackedKV.caps == expected
    # Module-level `caps` must remain kyojin_core.backends.caps (do not break existing API).
    assert qc_mod.caps is backend_caps


def test_tq_static_caps_and_no_shadow(tq_mod):
    expected = C.KVPoolCaps(paged=False, packed=True, light_rewind=True)
    assert tq_mod.KV_CAPS == expected
    assert tq_mod.TqKV.caps == expected
    assert tq_mod.caps is backend_caps


def test_packed_kv_o1_rewind_and_reset(qc_mod, monkeypatch: pytest.MonkeyPatch):
    kvwin = importlib.import_module("kyojin_core.kv.kvwin")
    kind = qc_mod.PackedKV()
    kk, vv = _FakeBuf(256, "kk"), _FakeBuf(256, "vv")
    sk, sv = _FakeBuf(256, "sk"), _FakeBuf(256, "sv")
    ring = types.SimpleNamespace(cfg=types.SimpleNamespace(Rc=64), cold_until=0, top=0)
    state: dict[str, Any] = {
        "kk": kk,
        "vv": vv,
        "sk": sk,
        "sv": sv,
        "_kvfmt": (4, 4),
        "_kvpage": 256,
        "_kvwin": ring,
        "n": 100,
    }
    assert kind.matches(state)

    def _forbid_write(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("qc_static.write must not be called during rewind")

    monkeypatch.setattr(qc_mod, "write", _forbid_write)

    # Small rewind (<= MAX_DRAFT) is O(1) and keeps the ring warm.
    small_keep = 100 - kvwin.MAX_DRAFT
    snap = kind.snapshot_light(state)
    assert kind.rewind(state, snap, 0) is True
    assert state["n"] == 100
    assert kind.rewind(state, {"n": 0}, small_keep) is True
    assert state["n"] == small_keep
    assert ring.cold_until == 0
    assert state["kk"] is kk and state["vv"] is vv
    assert state["sk"] is sk and state["sv"] is sv

    # Larger rewind marks ring cold in O(1) without touching backing buffers.
    assert kind.rewind(state, {"n": 0}, 10) is True
    assert state["n"] == 10
    assert ring.cold_until == 10 + 64
    assert state["kk"] is kk and state["vv"] is vv

    # Reset zeroes logical length in place and preserves backing buffers.
    state["n"] = 100
    assert kind.reset(state) is True
    assert state["n"] == 0
    assert ring.cold_until == 64
    assert state["kk"] is kk and state["vv"] is vv


def test_tq_kv_o1_rewind_and_reset(tq_mod, monkeypatch: pytest.MonkeyPatch):
    kind = tq_mod.TqKV()
    kw, vw = _FakeBuf(256, "tq_kw"), _FakeBuf(256, "tq_vw")
    ks, vs = _FakeBuf(256, "tq_ks"), _FakeBuf(256, "tq_vs")
    sk, sv = _FakeBuf(5, "tq_sk"), _FakeBuf(5, "tq_sv")
    rk, rv = _FakeBuf(336, "tq_rk"), _FakeBuf(336, "tq_rv")
    state: dict[str, Any] = {
        "tq_kw": kw,
        "tq_vw": vw,
        "tq_ks": ks,
        "tq_vs": vs,
        "tq_sk": sk,
        "tq_sv": sv,
        "tq_rk": rk,
        "tq_rv": rv,
        "_tqfmt": (6, 6, 4, 256, 336),
        "tq_hi": 40,
        "n": 40,
    }
    assert kind.matches(state)

    def _forbid_write(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("tq_static._write must not be called during rewind")

    monkeypatch.setattr(tq_mod, "_write", _forbid_write)
    monkeypatch.setattr(tq_mod, "_grow", _forbid_write)

    snap = kind.snapshot_light(state)
    assert snap["n"] == 40
    assert kind.rewind(state, {"n": 25}, 5) is True
    assert state["n"] == 30
    assert state["tq_kw"] is kw and state["tq_vw"] is vw
    assert state["tq_rk"] is rk and state["tq_rv"] is rv

    assert kind.reset(state) is True
    assert state["n"] == 0
    assert state["tq_kw"] is kw and state["tq_vw"] is vw


def test_assert_no_reencode_rewind_with_packed_and_tq_kinds(qc_mod, tq_mod):
    for kind, state in (
        (
            qc_mod.PackedKV(),
            {"kk": _FakeBuf(256, "kk"), "vv": _FakeBuf(256, "vv"), "_kvfmt": (4, 4), "n": 20},
        ),
        (
            tq_mod.TqKV(),
            {"tq_kw": _FakeBuf(256, "tq_kw"), "tq_vw": _FakeBuf(256, "tq_vw"), "_tqfmt": (6, 6, 4, 256, 336), "n": 20},
        ),
    ):
        store = _DictStateSlotStore(kind, state)
        assert isinstance(store, C.RawSlotStore)
        assert_no_reencode_rewind(store, 0, 12)
        assert state["n"] == 12
        assert store.encode_count == 0
        assert_no_reencode_rewind(store, 0, 0)
        assert store.raw_get(0) is None
        assert store.encode_count == 0
