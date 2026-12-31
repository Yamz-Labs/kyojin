"""mlx_batch.batch_spec_depth: K-lane rounds draft the head's own fixed depth, not the measured controller's cap (no controller drives a
batch round: the cap made every lane verify 1 + 7 rows). No model, no GPU."""
import types

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.server import mlx_batch as MB  # noqa: E402


def test_batch_depth_is_the_heads_fixed_depth_not_the_controller_cap():
    eng = types.SimpleNamespace(spec_depth=7, spec_depth_fixed=3)      # graph MTP head depth 3, controller cap 7 (policy maxd)
    assert MB.batch_spec_depth(eng) == 3


def test_batch_depth_falls_back_to_spec_depth():
    assert MB.batch_spec_depth(types.SimpleNamespace(spec_depth=4, spec_depth_fixed=0)) == 4
    assert MB.batch_spec_depth(types.SimpleNamespace(spec_depth=0, spec_depth_fixed=0)) == 0
