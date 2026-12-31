"""graph_spec.raw_moe_chunk: 8192 prefill rows for raw GGUF MoE experts on CUDA with VRAM headroom, a format / VRAM rule (no model name)"""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import sessions as S  # noqa: E402
from kyojin_core.spec import graph_spec as GS  # noqa: E402


def _vram(monkeypatch, free_gib, alloc_gib=0.0, reserved_gib=0.0):
    g = 2 ** 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (int(free_gib * g), 24 * g))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: int(reserved_gib * g))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: int(alloc_gib * g))
    monkeypatch.setattr(torch.version, "hip", None, raising=False)


def test_chunk_is_sized_by_the_free_vram(monkeypatch):
    be = types.SimpleNamespace(_moe_raw_gguf=True, device_kind="cuda")
    _vram(monkeypatch, 5.5)                                             # plain RTX 3090 idle headroom
    assert GS.raw_moe_chunk(be) == 8192
    assert GS._default_prefill_chunk(be, prompt_len=32000) == 8192      # past the 10K drop to 1024: the rule was gated at 32K
    _vram(monkeypatch, 3.4)                                             # with the spec head: 8192 OOMed the 32K request, 4096 fits
    assert GS.raw_moe_chunk(be) == 4096
    assert GS._default_prefill_chunk(be, prompt_len=32000) == 4096


def test_torch_cache_counts_as_headroom(monkeypatch):
    _vram(monkeypatch, 3.0, alloc_gib=10.0, reserved_gib=14.0)          # 3 free + 4 cached = 7 GiB: 8192
    assert GS.raw_moe_chunk(types.SimpleNamespace(_moe_raw_gguf=True)) == 8192


def test_no_rule_without_flag_or_headroom(monkeypatch):
    _vram(monkeypatch, 2.0)                                             # 4096 rows need 4096 x 0.33 MiB + 0.8 GiB = 2.12 GiB
    assert GS.raw_moe_chunk(types.SimpleNamespace(_moe_raw_gguf=True)) == 0
    _vram(monkeypatch, 20.0)
    assert GS.raw_moe_chunk(types.SimpleNamespace(_moe_raw_gguf=False)) == 0
    assert GS.raw_moe_chunk(types.SimpleNamespace()) == 0


def test_env_chunk_wins_and_pool_uses_the_rule(monkeypatch):
    _vram(monkeypatch, 5.5)
    be = types.SimpleNamespace(_moe_raw_gguf=True, device_kind="cuda")
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "2048")
    assert GS._default_prefill_chunk(be) == 2048
    pool = S.SessionPool.__new__(S.SessionPool)
    pool.be, pool._chunk = be, None
    assert pool.chunk == 2048
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK")
    assert pool.chunk == 8192
    pool.be = types.SimpleNamespace()
    assert pool.chunk == 2048


def test_rocm_default_chunk_is_solo_8192_when_memory_fits(monkeypatch):
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)
    g = 2 ** 30
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.version, "hip", "7.13", raising=False)
    be = types.SimpleNamespace(device_kind="rocm")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (12 * g, 120 * g))
    assert GS._default_prefill_chunk(be) == 8192                    # 8192 extra transient 3.1 GiB fits
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (2 * g, 120 * g))
    assert GS._default_prefill_chunk(be) == 4096                    # 4096 extra transient 1.7 GiB fits, 8192 does not
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 * g, 120 * g))
    assert GS._default_prefill_chunk(be) == 2048                    # neither candidate fits: fixed rows


def test_tight_vram_default_takes_the_largest_chunk_whose_transient_fits(monkeypatch):
    be = types.SimpleNamespace(_moe_raw_gguf=False, device_kind="cuda")        # quantised weights, no raw experts: no raw_moe_chunk rule
    _vram(monkeypatch, 3.0)                                                    # < 5.5 GiB free: the old default was 1024
    assert GS._default_prefill_chunk(be, prompt_len=8000) == 4096              # 3072 rows * 0.5 MiB + 1 GiB = 2.5 GiB
    assert GS._default_prefill_chunk(be, prompt_len=32000) == 4096
    assert GS._default_prefill_chunk(be, prompt_len=40000) == 1024             # beyond the measured 32K range
    _vram(monkeypatch, 2.0)                                                    # 2048 rows need 1.5 GiB
    assert GS._default_prefill_chunk(be, prompt_len=8000) == 2048
    _vram(monkeypatch, 1.2)
    assert GS._default_prefill_chunk(be, prompt_len=8000) == 1024
