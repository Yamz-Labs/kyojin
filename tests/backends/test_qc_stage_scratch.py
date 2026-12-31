"""Quantized-cache prefill staging scratch (kv/paged.stage_buffers): the fp16 copy of the referenced window is sized to a
multiple of 64 pages (never above the former power of two), and a scratch that the allocator cannot give returns None, so the call takes
the direct path instead of failing (Q27 RTX 245K: 2 x 1 GiB with 0.9 GiB free). CPU tensors: no GPU needed."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.kv import paged as PG  # noqa: E402


def test_pages_round_to_64_never_above_the_power_of_two():
    assert PG.stage_pages(1) == 1                      # pow2 below the 64-page step
    assert PG.stage_pages(33) == 64
    assert PG.stage_pages(65) == 128
    assert PG.stage_pages(960) == 960                  # 245760 tokens / 256-token pages: no 1024-page round-up
    assert PG.stage_pages(1000) == 1024
    assert PG.stage_pages(1025) == 1088                # pow2 would be 2048
    for n in range(1, 3000, 7):
        p = PG.stage_pages(n)
        assert n <= p <= 1 << (n - 1).bit_length()


def test_buffers_shape_and_dtype(monkeypatch):
    kd, vd = PG.stage_buffers(65, 16, 2, 8, "cpu")
    assert kd.shape == vd.shape == (128, 16, 2, 8) and kd.dtype == vd.dtype == torch.half


def _oom(*a, **k):
    raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1024.00 MiB")


def test_out_of_memory_takes_the_direct_path(monkeypatch):
    monkeypatch.setattr(torch, "empty", _oom)
    assert PG.stage_buffers(960, 256, 4, 256, "cpu") is None


def test_stage_scratch_refused_when_it_would_starve_the_next_op(monkeypatch):
    monkeypatch.setattr(PG, "STAGE_MARGIN_MB", 1024)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (int(1.5 * 2 ** 30), 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: 0)
    assert PG.stage_short(2 << 30, "cuda:0")            # 2 GiB scratch on 1.5 GiB free
    assert not PG.stage_short(256 << 20, "cuda:0")      # 256 MiB leaves 1.25 GiB
    monkeypatch.setattr(PG, "STAGE_MARGIN_MB", 0)
    assert not PG.stage_short(2 << 30, "cuda:0")
