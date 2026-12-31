"""Tests for backend-neutral MoE and sparse-indexer dispatch policies."""

from __future__ import annotations

import subprocess
import sys

import pytest

from kyojin_core.engine.indexer_policy import VERIFY_MAX_ROWS, choose_indexer_path
from kyojin_core.engine.moe_policy import (
    CUDA_DEFAULT,
    MLX_DEFAULT,
    ROCM_DEFAULT,
    MoeCostTable,
    SkewState,
    choose_moe_path,
    gather_step,
    pf_rows,
    union_rows,
    union_wins,
)


def test_zero_framework_imports():
    code = (
        "import sys\n"
        "import kyojin_core.engine.moe_policy, kyojin_core.engine.indexer_policy\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'mlx', 'mlx_lm', 'numpy')]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]


def test_default_tables_match_verified_mlx_values():
    assert MLX_DEFAULT.pf_min == 96
    assert MLX_DEFAULT.max_pairs == 256
    assert MLX_DEFAULT.max_pairs_big == 1024
    assert MLX_DEFAULT.hotk == 4
    assert MLX_DEFAULT.gm_pf_min == 96
    assert CUDA_DEFAULT.max_pairs == 256
    assert CUDA_DEFAULT.max_pairs_big == 1024
    assert ROCM_DEFAULT.max_pairs == 256
    assert ROCM_DEFAULT.max_pairs_big == 1024


@pytest.mark.parametrize("table", [MLX_DEFAULT, CUDA_DEFAULT, ROCM_DEFAULT], ids=["mlx", "cuda", "rocm"])
@pytest.mark.parametrize("rows", list(range(1, 129)))
def test_choose_moe_path_no_dead_zone(table, rows):
    route = choose_moe_path(rows, 6, 256, table)
    assert route in ("solo", "grouped", "hot", "prefill")
    if rows == 1:
        assert route == "solo"
    else:
        assert route != "solo"


def test_pf_rows_and_gather_step():
    assert pf_rows(256, 6, MLX_DEFAULT) == 96
    assert pf_rows(256, 1, MLX_DEFAULT) == 257
    assert gather_step(6, MLX_DEFAULT) == 1024 // 6
    capped = MoeCostTable(
        pf_min=96,
        pf_scale=0.0,
        max_pairs=256,
        max_pairs_big=1024,
        hotk=4,
        gm_pf_min=96,
        gather_step_cap=16,
    )
    assert gather_step(6, capped) == 16


def test_choose_moe_path_solo_grouped_hot_prefill():
    assert choose_moe_path(1, 6, 256, MLX_DEFAULT) == "solo"
    assert choose_moe_path(0, 6, 256, MLX_DEFAULT) == "solo"
    assert choose_moe_path(2, 6, 256, MLX_DEFAULT) == "grouped"
    assert choose_moe_path(3, 6, 256, MLX_DEFAULT) == "grouped"
    assert choose_moe_path(4, 6, 256, MLX_DEFAULT) == "hot"
    assert choose_moe_path(60, 6, 256, MLX_DEFAULT, allow_big=True) == "hot"
    assert choose_moe_path(60, 6, 256, MLX_DEFAULT, allow_big=False) == "prefill"
    assert choose_moe_path(96, 6, 256, MLX_DEFAULT) == "prefill"


def test_choose_moe_path_exact_forces_gemv_only():
    assert choose_moe_path(1, 6, 256, MLX_DEFAULT, exact=True) == "solo"
    assert choose_moe_path(4, 6, 256, MLX_DEFAULT, exact=True) == "grouped"
    assert choose_moe_path(128, 6, 256, MLX_DEFAULT, exact=True, skew=lambda static: True) == "grouped"


def test_choose_moe_path_pigeonhole_and_skew():
    # Pigeonhole: T=20, k=6 => P=120, E=60 <= 0.53 * 120 = 63.6 => prefill
    assert choose_moe_path(20, 6, 60, MLX_DEFAULT) == "prefill"
    def skew(unique, T, k=6):                          # a layer whose last step had `unique` experts for the same T rows
        s = SkewState()
        s.note(unique, T * k, T)
        return lambda static: s.use_prefill(static, k=k, T=T, up_max=0.53, last_pf=None, count=lambda: None)
    # High skew from previous step: U/P = 50/120 <= 0.53 => prefill
    assert choose_moe_path(20, 6, 256, MLX_DEFAULT, skew=skew(50, 20)) == "prefill"
    # Low skew from previous step: U/P = 100/120 > 0.53 => hot
    assert choose_moe_path(20, 6, 256, MLX_DEFAULT, skew=skew(100, 20)) == "hot"
    # Below auto_skew_min_t: the estimate is ignored
    assert choose_moe_path(8, 6, 256, MLX_DEFAULT, skew=skew(1, 8)) == "hot"


def test_choose_moe_path_hotk_disabled_uses_grouped():
    tbl = MoeCostTable(
        pf_min=96,
        pf_scale=0.0,
        max_pairs=256,
        max_pairs_big=1024,
        hotk=0,
        gm_pf_min=96,
    )
    assert choose_moe_path(8, 6, 256, tbl) == "grouped"


def test_indexer_short_ctx():
    assert choose_indexer_path(1, 0, 2048) == "short_ctx"
    assert choose_indexer_path(4, 1024, 2048) == "short_ctx"
    assert choose_indexer_path(16, 2048, 2048) == "short_ctx"


def test_indexer_decode_row():
    assert choose_indexer_path(1, 8192, 2048) == "decode_row"
    assert choose_indexer_path(1, 131072, 2048, is_cand_src=True) == "decode_row"


@pytest.mark.parametrize("rows", list(range(2, VERIFY_MAX_ROWS + 1)))
def test_indexer_sp18_verify_invariant(rows):
    assert VERIFY_MAX_ROWS == 8
    assert choose_indexer_path(rows, 131072, 2048) == "verify_rows"
    assert (
        choose_indexer_path(
            rows,
            262144,
            2048,
            is_cand_src=True,
            uses_cand=True,
            has_cand_ids=True,
            sel_multi_min=1024,
        )
        == "verify_rows"
    )


def test_indexer_prefill_flat():
    assert choose_indexer_path(VERIFY_MAX_ROWS + 1, 8192, 2048) == "prefill_flat"
    assert choose_indexer_path(128, 131072, 2048) == "prefill_flat"


def test_rows_grouped_by_expert_until_the_pairs_fill_the_pack():
    assert union_wins(24, 4, 32, 4.0) and not union_wins(25, 4, 32, 4.0)          # 3 pairs per expert of the pack
    assert union_wins(16, 8, 64, 6.0) and not union_wins(17, 8, 64, 6.0)          # 2 where a decode costs more bits
    assert union_rows(4, 2048, 1792, 12 << 20, 16384) >= 128 and union_rows(64, 2048, 512, 12 << 20, 16384) >= 8
