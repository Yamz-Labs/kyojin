# SPDX-License-Identifier: MIT
"""CPU-only checks of the one-row MLA chunk rule and the fused FP4 decode tables (no model, no Metal launch)."""
import pytest

pytest.importorskip("mlx.core")


def test_ck_for_one_row_only():
    from kyojin_core.ext.mlx import sparse_attn as DA
    assert DA.CK == 64
    assert DA.ck_for(512) == 32                                      # DS4.1: top-k 512 -> 20 chunks, 160 threadgroups, DS=1
    assert DA.ck_for(64) == 32
    assert DA.ck_for(513) == 64                                      # hy4 / long lists stay at 64
    assert DA.ck_for(2048) == 64


def test_kernel_variants_carry_dynamic_chunk_and_signed_tables():
    from kyojin_core.ext.mlx import sparse_attn as DA, idx_score as DD
    for src in (DA._P1S, DA._P1SP):
        assert "constexpr uint KPT = uint(CK) / 32;" in src
        assert "constexpr uint EPT = uint(CK) / 16;" in src
        assert "for (uint kt = 0; kt < uint(CK) / 8; ++kt)" in src
    assert "uint(CK)" in DA._P1R and "uint(CK)" in DA._P1RP
    assert "FP4_SLUTB[16]" in DA._HEADER_P and "FP4_LUTB" not in DA._HEADER_P
    assert "FP4_SLUT[16]" in DD._HEADER_P
    assert "FP4_SLUT[" in DD._SCORE_P_NAX and "FP4_SLUT[" in DD._SCORE_ROWS_P_NAX
    assert "(c0 & 8u)" not in DD._SCORE_P_NAX and "(c0 & 8u)" not in DD._SCORE_ROWS_P_NAX


def test_signed_fp4_table_is_exact_negation():
    from kyojin_core.ext.mlx import sparse_attn as DA
    assert "0x8000" in DA._HEADER_P                                  # -0.0 preserved (same bits as the old ternary)
    assert "0xC600" in DA._HEADER_P                                  # -6.0
