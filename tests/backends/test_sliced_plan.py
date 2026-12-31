"""CUDA sliced-mgemm tables (backends/linear_merge.sliced_plan over graph/linear_merge_plan.sliced_layout); CPU tensors, no launch."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import linear_merge as LMC
from kyojin_core.graph.linear_merge_plan import sliced_layout
from kyojin_core.ref.exl3_k import exl3_bpb


def _inner(n, k=4, kin=512):
    return types.SimpleNamespace(K=k, mcg=False, mul1=True, in_features=kin, out_features=n, bias=None,
                                 trellis=torch.zeros(kin // 16, n // 16, exl3_bpb(k), dtype=torch.int16),
                                 suh=torch.zeros(kin, dtype=torch.float16), svh=torch.zeros(n, dtype=torch.float16))


def test_layout_cuts_every_member_into_equal_slices():
    assert sliced_layout([_inner(512), _inner(1024)]) == {"width": 512, "widths": [512, 1024], "targets": [0, 1, 1], "offsets": [0, 0, 512]}
    assert sliced_layout([_inner(512), _inner(128)]) is None                  # slice width below the floor
    assert sliced_layout([_inner(512), _inner(512, k=3)]) is None


def test_plan_pointers_follow_the_layout():
    a, b = _inner(512), _inner(1024)
    p = LMC.sliced_plan([a, b], "cpu", types.SimpleNamespace(exl3_mgemm=None))
    step = 512 // 16 * exl3_bpb(4) * 2
    assert p["trellis"].tolist() == [a.trellis.data_ptr(), b.trellis.data_ptr(), b.trellis.data_ptr() + step]
    assert p["svh"].tolist() == [a.svh.data_ptr(), b.svh.data_ptr(), b.svh.data_ptr() + 1024]
    assert p["n_stride"].tolist() == [512, 1024, 1024] and p["num_slices"] == 3 and p["num_src"] == 2
    assert LMC.sliced_plan([a, b], "cpu", types.SimpleNamespace()) is None     # no exl3_mgemm
