"""ExpertStack codebook detection (exl3_kernels._precheck_raw_stack): one uniform codebook per stack, 3inst (neither marker, the EXL3 default) is accepted
with code 2, mcg = 1, mul1 = 0; a stack that mixes codebooks still refuses; all uniform codebooks are eligible for prefill precheck (backend support is
checked separately by moe_prefill.supported)."""
import types

import pytest

pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as X  # noqa: E402


class _T:
    def __init__(self, shape, fmt):
        self.shape, self.fmt = shape, fmt


class _Mat:
    def __init__(self, n_out16, n_in16, kb2, E, markers):
        self.n_experts = E
        self._p = [{"trellis": _T((n_in16, n_out16, kb2 * 8 // 2 if False else kb2 * 8), "i16"), "suh": _T((1,), "f16"), "svh": _T((1,), "f16"),
                    **{m: object() for m in markers[e]}} for e in range(E)]

    def __getitem__(self, e):
        return types.SimpleNamespace(parts=self._p[e])


def _stack(markers_per_expert, E=4):
    H, I = 2048 // 16, 768 // 16
    kb2 = 6                                                      # K = 3
    g = _Mat(I, H, kb2, E, markers_per_expert)                   # sh = (in/16, out/16, ..): gate shape (H, I)
    up = _Mat(I, H, kb2, E, markers_per_expert)
    dn = _Mat(H, I, kb2, E, markers_per_expert)
    return g, up, dn


@pytest.mark.parametrize("marker,code", [(("mul1",), 0), (("mcg",), 1), ((), 2)])
def test_uniform_codebooks_accepted(marker, code):
    g, up, dn = _stack([marker] * 4)
    out = X._precheck_raw_stack(g, up, dn, purpose="dec")
    assert out[3] == code
    pf = X._precheck_raw_stack(g, up, dn, purpose="any")
    assert pf[3] == code


@pytest.mark.parametrize("mix", [[("mul1",), ("mcg",), ("mul1",), ("mul1",)], [("mul1",), (), ("mul1",), ("mul1",)], [(), (), (), ("mcg",)]])
def test_mixed_codebooks_refuse(mix):
    g, up, dn = _stack(mix)
    with pytest.raises(ValueError, match="codebook"):
        X._precheck_raw_stack(g, up, dn, purpose="dec")


@pytest.mark.parametrize("marker,code", [(("mul1",), 0), (("mcg",), 1), ((), 2)])
def test_prefill_accepts_all_uniform_codebooks(marker, code):
    g, up, dn = _stack([marker] * 4)
    out = X._precheck_raw_stack(g, up, dn, purpose="prefill")
    assert out[3] == code


def test_prefill_mixed_codebooks_refuse():
    g, up, dn = _stack([("mul1",), ("mcg",), ("mul1",), ("mul1",)])
    with pytest.raises(ValueError, match="codebook"):
        X._precheck_raw_stack(g, up, dn, purpose="prefill")
