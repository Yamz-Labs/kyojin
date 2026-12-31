"""spec/graph_spec.py profile_chunk_cap: a served-default profile's big prefill chunk drops to 1024 rows on tight free VRAM; a caller's chunk never does."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec import graph_spec as GS


def _vram(monkeypatch, free_gib, accel=True):
    from kyojin_core.backends import caps
    monkeypatch.setattr(caps, "current", lambda *a, **k: types.SimpleNamespace(accel=accel))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(free_gib * (1 << 30)), 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)


def test_tight_vram_caps_the_profile_chunk(monkeypatch):
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK_PROFILE", "1")
    _vram(monkeypatch, 1.5)
    assert GS.profile_chunk_cap(4096) == 1024
    assert GS.profile_chunk_cap(512) == 512


def test_ample_vram_keeps_the_profile_chunk(monkeypatch):
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK_PROFILE", "1")
    _vram(monkeypatch, 6.3)
    assert GS.profile_chunk_cap(4096) == 4096


def test_a_caller_chunk_is_never_capped(monkeypatch):
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK_PROFILE", raising=False)
    _vram(monkeypatch, 0.5)
    assert GS.profile_chunk_cap(4096) == 4096


def test_no_accelerator_never_caps(monkeypatch):
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK_PROFILE", "1")
    _vram(monkeypatch, 0.5, accel=False)
    assert GS.profile_chunk_cap(4096) == 4096


def test_mid_vram_keeps_the_chunk_whose_own_transient_fits(monkeypatch):
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK_PROFILE", "1")
    _vram(monkeypatch, 2.7)                                    # 4096 rows: 3072 * 0.5 MiB + 1 GiB = 2.5 GiB needed
    assert GS.profile_chunk_cap(4096) == 4096
    _vram(monkeypatch, 2.3)
    assert GS.profile_chunk_cap(4096) == 1024


def _tight(monkeypatch, free_gib, prompt_len, slots):
    """_default_prefill_chunk on a 24 GiB CUDA device with `free_gib` free and `slots` served slots"""
    from kyojin_core.backends import caps
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)
    _vram(monkeypatch, free_gib)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(free_gib * (1 << 30)), 24 << 30))
    monkeypatch.setattr(caps, "of", lambda *a, **k: types.SimpleNamespace(prefill_rows=0, vram_prefill=True, accel=True))
    monkeypatch.setattr(GS, "raw_moe_chunk", lambda be: 0)
    GS.set_served_slots(slots)
    try:
        return GS._default_prefill_chunk(None, prompt_len=prompt_len)
    finally:
        GS.set_served_slots(1)


def test_slot_margin_grows_per_extra_slot():
    assert GS.slot_margin_gib(1) == GS.PROFILE_CHUNK_MARGIN_GIB
    assert GS.slot_margin_gib(8) == GS.PROFILE_CHUNK_MARGIN_GIB + 7 * GS.PROFILE_CHUNK_SLOT_GIB


def test_tight_fit_one_slot_keeps_the_big_chunk(monkeypatch):
    assert _tight(monkeypatch, 4.0, 8192, 1) == 4096


def test_tight_fit_eight_slots_falls_back(monkeypatch):
    assert _tight(monkeypatch, 4.0, 8192, 8) == GS.PREFILL_CHUNK
