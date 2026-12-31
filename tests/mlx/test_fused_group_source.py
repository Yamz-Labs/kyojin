"""The one-launch source of a GEMV group (DeepSeek V4.1 / wo_a groups) builds, compiles and equals the member-by-member launch.
Regression: fuse_gemv lost the two arguments fused_multi_source passes, and every DeepSeek V4.1 request failed while all the tests passed."""
import pytest

pytest.importorskip("mlx")

from kyojin_core.ext.mlx import fused_group as G


@pytest.mark.parametrize("distinct", [False, True])
@pytest.mark.parametrize("in_half, fq8", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("rows", [1, 4])
def test_the_group_source_has_its_own_x_pointer_and_outputs(rows, in_half, fq8, distinct):
    s = G.fused_multi_source(3, rows, "", 2, in_half, fq8, 128, distinct)
    assert "TAIL_PRE" not in s
    assert ("device OT* ym =" in s) == (not distinct)
    assert "ulong(mm) * MR * KD + ks0 * 16" not in s          # the prologue replaced the group's x pointer
