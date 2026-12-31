# SPDX-License-Identifier: MIT
"""MtpDrafter keeps its captured fill + chain only while the allocator maps with expandable_segments (server/alloc.apply_default or the user's
*_ALLOC_CONF): without it the drafter's first replay after a long prefill read freed memory (hy4 Strix -c 65536: hipErrorIllegalAddress)."""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from kyojin_core.backends import caps
from kyojin_core.server import alloc
from kyojin_core.spec.heads import paired_mtp as gm


@pytest.fixture
def accel_drafter(monkeypatch):
    for k in caps.ALLOC_CONF_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(caps, "_EXPANDABLE", [False], raising=False)
    monkeypatch.setattr(gm.caps, "current", lambda *a: SimpleNamespace(accel=True, expandable_segments=True, expandable_segments_big_pack_skip=False))
    monkeypatch.setattr(gm.caps, "on_accel", lambda dev: True)
    dr = gm.MtpDrafter.__new__(gm.MtpDrafter)
    dr.OPS, dr.dev, dr._head_cap = "torch", "cuda", True
    return dr


def test_no_expandable_keeps_the_eager_chain(accel_drafter):
    assert not accel_drafter._graph_ok()


def test_expandable_from_the_server_default(accel_drafter, monkeypatch):
    got = []
    t = SimpleNamespace(version=SimpleNamespace(hip="7"), cuda=SimpleNamespace(is_available=lambda: True),
                        _C=SimpleNamespace(_accelerator_setAllocatorSettings=got.append))
    monkeypatch.setattr(caps, "current", lambda *a: SimpleNamespace(accel=True, expandable_segments=True, expandable_segments_big_pack_skip=False))
    assert alloc.apply_default({"KYOJIN_EXPANDABLE_SEGMENTS": "1"}, t) == alloc.SETTING and got == [alloc.SETTING]
    assert caps.expandable_active() and accel_drafter._graph_ok()


def test_expandable_from_the_user_alloc_conf(accel_drafter, monkeypatch):
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8, expandable_segments:True")
    assert accel_drafter._graph_ok()
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:False")
    assert not accel_drafter._graph_ok()


def test_rejected_setting_keeps_it_off(accel_drafter, monkeypatch):
    def boom(s):
        raise RuntimeError("unknown option")
    t = SimpleNamespace(version=SimpleNamespace(hip="7"), cuda=SimpleNamespace(is_available=lambda: True), _C=SimpleNamespace(_accelerator_setAllocatorSettings=boom))
    monkeypatch.setattr(caps, "current", lambda *a: SimpleNamespace(accel=True, expandable_segments=True, expandable_segments_big_pack_skip=False))
    assert alloc.apply_default({"KYOJIN_EXPANDABLE_SEGMENTS": "1"}, t) is None
    assert not caps.expandable_active() and not accel_drafter._graph_ok()
