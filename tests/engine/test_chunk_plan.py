"""engine.chunk.solo_chunk: the ONE MemoryPlan prefill chunk decision shared by torch and MLX (PORTS_1218 row 13): a lone
prefiller takes the largest candidate whose EXTRA transient over the base chunk fits the free bytes the plan reports; with live
decoders the caller keeps the base chunk (today's chunk / the mixed-step budget). torch reads it through graph_spec.rocm_solo_rows
(fixed-rows build: base = caps.prefill_rows 2048), MLX through mlx_engine.budget_chunk (the halving ladder chunk..floor)."""
import pytest

from kyojin_core.engine.chunk import SOLO_ROWS, solo_chunk

GIB = 2 ** 30
ROW = 0.35 / 1024 * GIB                 # PF_BIG_ROW_MIB per extra prefill row (torch)


def test_lone_prefill_takes_the_largest_candidate_that_fits():
    assert SOLO_ROWS == (8192, 4096)
    assert solo_chunk(2048, int(3.2 * GIB), ROW, GIB) == 8192       # 8192 extra transient 3.1 GiB <= 3.2
    assert solo_chunk(2048, int(2.0 * GIB), ROW, GIB) == 4096       # 4096 extra 1.7 GiB fits, 8192 does not
    assert solo_chunk(2048, int(1.6 * GIB), ROW, GIB) == 2048       # neither fits: the base chunk


def test_base_and_unknown_memory():
    assert solo_chunk(2048, None, ROW, GIB) == 2048                 # free bytes unknown: today's chunk
    assert solo_chunk(8192, 100 * GIB, ROW, GIB) == 8192            # base already the top rung
    assert solo_chunk(9000, 100 * GIB, ROW, GIB) == 9000
    assert solo_chunk(512, 7 * GIB, 2 ** 20, 0, candidates=(8192, 4096)) == 4096    # 8192 needs 7.5 GiB, 4096 3.5 GiB
    assert solo_chunk(512, 0, 2 ** 20, 0, candidates=(2048, 1024)) == 512     # nothing fits: the base


def test_torch_plan_uses_the_shared_rule(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.spec import graph_spec as GS
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    row, margin = GS.PF_BIG_ROW_MIB * 2 ** 20, GS.PF_BIG_MARGIN_GIB * GIB
    for free in (1.6, 2.0, 3.2, 8.0):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, f=free: (int(f * GIB), 120 * GIB))
        assert GS.rocm_solo_rows(2048) == solo_chunk(2048, int(free * GIB), row, margin)


def test_mlx_plan_uses_the_shared_rule():
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    ladder = (8192, 4096, 2048, 1024)
    for free in (0, 1, 4, 8, 15.9, 16, 64):
        f = int(free * GIB)
        base = 512
        assert mlx_meta.budget_chunk(8192, f) == solo_chunk(base, f, ME.CHUNK_ROW_BYTES, base * ME.CHUNK_ROW_BYTES, ladder)
    assert mlx_meta.budget_chunk(8192, 8 * GIB) == 4096                   # the ladder rung whose own transient fits
    assert mlx_meta.budget_chunk(8192, None) == 8192                      # unknown free memory: as asked
    assert mlx_meta.budget_chunk(512, 0) == 512                           # never below / above the asked chunk
