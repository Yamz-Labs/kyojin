"""The shared CUDA / ROCm dispatch gates (backends/torch_hc_gates.py) decline every call that is not on a GPU kernel contract (CPU run)."""
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402

from kyojin_core.backends import torch_hc_gates as G
from kyojin_core.ext.portable_glue import LAUNCH
from kyojin_core.graph import hc_mix as HX


def test_cpu_tensors_miss_every_gate():
    cur = torch.zeros(4, 64)
    w = torch.zeros(64, 128)
    calls = []
    be = G.HcGateBlocks()                         # no K: a launch would raise
    be._ref_call = lambda name, *a, **k: name
    assert be.loop_control(cur, cur, eps=1e-6, down=w, gain=torch.zeros(64, 64), forget=torch.zeros(64, 64)) == "loop_control"
    assert be.depth_mix(cur, cur, n_query=1, eps=1e-6, query=torch.zeros(64)) == "depth_mix"
    x = torch.zeros(2, 4, 64)
    kw = dict(hc=4, eps=1e-6, norm=torch.zeros(256), down=torch.zeros(8, 256), up=torch.zeros(256, 8))

    class Kit:
        g, any_format, lanes = LAUNCH, False, 1

        def plan(self, s, x):
            calls.append(s)

    assert HX.gated_mix(Kit(), x, use_combine=False, **kw) is None
    assert HX.residual_gated_mix(Kit(), x, torch.zeros(2, 4), torch.zeros(2, 64), torch.float32, use_combine=False, **kw) is None
    assert not calls
