"""graph_spec prefill scheduling: prefill_big_chunk (MoE shares the VRAM test, extra expert transient per row) and
rocm_solo_rows (largest 8192/4096 candidate whose extra transient fits; fixed rows when tight)."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as GS  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK_PROFILE", raising=False)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)


def _mem(monkeypatch, free_gib, reserved_gib=0.0, alloc_gib=0.0, fail=False):
    g = 2 ** 30

    def info(*a):
        if fail:
            raise RuntimeError("no device")
        return int(free_gib * g), 120 * g

    monkeypatch.setattr(torch.cuda, "mem_get_info", info)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: int(reserved_gib * g))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: int(alloc_gib * g))


class _G:
    def __init__(self, blocks):
        self.blocks = set(blocks)

    def required_blocks(self):
        return self.blocks


def _ex(*blocks):
    return types.SimpleNamespace(g=_G(blocks))


def _be(kind="cuda"):
    return types.SimpleNamespace(device_kind=kind)


def test_dense_prefill_big_chunk_follows_free_vram(monkeypatch):
    ex = _ex("mlp", "attn")
    _mem(monkeypatch, 2.5)                                         # 4096 -> 8192 needs 4096*0.35 MiB + 1 GiB = 2.4 GiB
    assert GS.prefill_big_chunk(4096, 12000, be=_be(), ex=ex) == 8192
    _mem(monkeypatch, 2.3)
    assert GS.prefill_big_chunk(4096, 12000, be=_be(), ex=ex) == 4096


def test_prefill_big_chunk_takes_the_largest_rung_that_fits(monkeypatch):
    ex = _ex("mlp", "attn")
    _mem(monkeypatch, 3.0)                                         # 1024 -> 8192 needs 3.45 GiB, 4096 rows 2.05, 2048 rows 1.35
    assert GS.prefill_big_chunk(1024, 12000, be=_be(), ex=ex) == 4096
    _mem(monkeypatch, 1.5)
    assert GS.prefill_big_chunk(1024, 12000, be=_be(), ex=ex) == 2048
    _mem(monkeypatch, 1.2)
    assert GS.prefill_big_chunk(1024, 12000, be=_be(), ex=ex) == 1024
    _mem(monkeypatch, 3.0)                                         # 7300 rows left: one pass needs 3.15 GiB, not fitting; 4096 does
    assert GS.prefill_big_chunk(1024, 7300, be=_be(), ex=ex) == 4096
    assert GS.prefill_big_chunk(1024, 3640, be=_be(), ex=ex) == 3640   # one pass of the rows left (1.9 GiB), not priced as 8192


def test_moe_prefill_big_chunk_counts_expert_transient(monkeypatch):
    ex = _ex("moe_experts", "attn")
    _mem(monkeypatch, 3.0)                                         # dense fits at 3.0, MoE 4096*0.68 MiB + 1 GiB = 3.72 does not
    assert GS.prefill_big_chunk(4096, 12000, be=_be(), ex=ex) == 4096
    _mem(monkeypatch, 3.8)
    assert GS.prefill_big_chunk(4096, 12000, be=_be(), ex=ex) == 8192


def test_prefill_big_chunk_keeps_override_and_defaults(monkeypatch):
    ex = _ex("mlp")
    _mem(monkeypatch, 20.0)
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "4096")              # explicit caller chunk is never widened
    assert GS.prefill_big_chunk(4096, 12000, be=_be(), ex=ex) == 4096
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK_PROFILE", "1")         # served profile may still take the VRAM rule
    assert GS.prefill_big_chunk(4096, 12000, be=_be(), ex=ex) == 8192
    assert GS.prefill_big_chunk(4096, 4096, be=_be(), ex=ex) == 4096  # one chunk left
    assert GS.prefill_big_chunk(8192, 12000, be=_be(), ex=ex) == 8192
    assert GS.prefill_big_chunk(4096, 12000, be=_be("rocm"), ex=ex) == 4096  # no vram_prefill profile
    _mem(monkeypatch, 20.0, fail=True)
    assert GS.prefill_big_chunk(4096, 12000, be=_be(), ex=ex) == 4096


def test_rocm_solo_rows_picks_largest_fitting_candidate(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(3.2 * 2 ** 30), 120 * 2 ** 30))
    assert GS.rocm_solo_rows(2048) == 8192                          # 8192 extra transient 3.1 GiB fits
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(2.0 * 2 ** 30), 120 * 2 ** 30))
    assert GS.rocm_solo_rows(2048) == 4096                          # 4096 extra transient 1.7 GiB fits, 8192 does not
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(1.6 * 2 ** 30), 120 * 2 ** 30))
    assert GS.rocm_solo_rows(2048) == 2048                          # neither fits: fixed rows


def test_rocm_solo_rows_cache_headroom_and_edges(monkeypatch):
    g = 2 ** 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(1.0 * g), 120 * g))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: int(3.0 * g))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: int(0.8 * g))
    assert GS.rocm_solo_rows(2048) == 8192                          # 1.0 free + 2.2 cached = 3.2 GiB
    assert GS.rocm_solo_rows(8192) == 8192                          # fixed rows already the cap
    assert GS.rocm_solo_rows(9000) == 9000
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (_ for _ in ()).throw(RuntimeError("no device")))
    assert GS.rocm_solo_rows(2048) == 2048
