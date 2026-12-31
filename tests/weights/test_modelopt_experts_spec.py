"""Pins the one ModelOpt stacked-experts reader shared by the torch and mlx loaders."""
import pytest
from kyojin_core.weights import nvfp4


class _T:
    def __init__(self, native=""):
        self.native = native


class _WS(dict):
    def get(self, k, d=None):
        return dict.get(self, k, d)


def test_modes_and_rows():
    ws = _WS()
    assert nvfp4.modelopt_experts_spec(ws, "a.weight", _T(), (2, 4, 64), (2, 4, 8)) == ("nvfp4", None, "concat")
    assert nvfp4.modelopt_experts_spec(ws, "a.weight", _T(), (2, 4, 64), (2, 4, 2))[0] == "mxfp8"
    assert nvfp4.modelopt_experts_spec(ws, "x.gate_up.weight", _T("w13_weight"), (2, 4, 64), (2, 4, 8))[2] == "interleaved"


def test_outer_scale_and_errors():
    ws = _WS({"a.amax": 1, "a.outer_scale_denominator": 2})
    assert nvfp4.modelopt_experts_spec(ws, "a.weight", _T(), (2, 4, 64), (2, 4, 8))[1] == (1, 2)
    with pytest.raises(ValueError, match="incomplete"):
        nvfp4.modelopt_experts_spec(_WS({"a.amax": 1}), "a.weight", _T(), (2, 4, 64), (2, 4, 8))
    with pytest.raises(ValueError, match="neither"):
        nvfp4.modelopt_experts_spec(ws, "a.weight", _T(), (2, 4, 64), (2, 4, 16))
    with pytest.raises(ValueError, match="invalid"):
        nvfp4.modelopt_experts_spec(ws, "a.weight", _T(), (2, 4, 64), (2, 4, 0))


def test_experts_arrays_shared_read():
    import numpy as np
    w, s = np.arange(2 * 4 * 32, dtype=np.uint8).reshape(2, 4, 32), np.ones((2, 4, 4), np.uint8)

    class _B(_T):
        def __init__(self, a):
            super().__init__()
            self.a, self.shape = a, a.shape
    ws = _WS({"a.block_scale": _B(s)})
    ow, os_, mode, outer, rows = nvfp4.modelopt_experts_arrays(ws, "a.weight", _B(w), lambda x: x.a.tobytes())
    assert (ow == w).all() and (os_ == s).all() and (mode, outer, rows) == ("nvfp4", None, "concat")
    with pytest.raises(ValueError):
        nvfp4.modelopt_experts_arrays(ws, "a.weight", _B(w[..., :30]), lambda x: x.a.tobytes())
