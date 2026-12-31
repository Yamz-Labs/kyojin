# SPDX-License-Identifier: MIT
import numpy as np
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.graph.moe_block import parse_swiglu
from kyojin_core.backends import exl3_kernels as EK
from kyojin_core.graph.exl3_experts import ExpertStack, RoutedKernels, StackExperts
from kyojin_core.graph.expert_pass import run_switch


class _FakePart:
    def __init__(self, arr: np.ndarray, fmt: str):
        self._arr = arr
        self.fmt = fmt
        self.shape = arr.shape

    def view(self):
        return self._arr.view(np.uint8).reshape(-1)


class _FakeExl3Tensor:
    fmt = "exl3"

    def __init__(self, name, h, i, trellis_w, cb="mul1"):
        self.name = name
        self.shape = (i, h)
        tr = np.zeros((h // 16, i // 16, trellis_w), dtype=np.int16)
        self.parts = {
            "trellis": _FakePart(tr, "i16"),
            "suh": _FakePart(np.ones((h,), dtype=np.float16), "f16"),
            "svh": _FakePart(np.ones((i,), dtype=np.float16), "f16"),
        }
        if cb in ("mul1", "mcg"):
            self.parts[cb] = _FakePart(np.zeros((1,), dtype=np.int32), "i32")


class _FakeIndexStack:
    fmt = "stack"

    def __init__(self, tensors):
        self._ts = tensors
        self.n_experts = len(tensors)

    def __getitem__(self, e):
        return self._ts[int(e)]


def test_parse_swiglu_and_stack_detection():
    assert parse_swiglu("swiglu") == (True, 0.0)
    assert parse_swiglu("silu", 5.0) == (True, 5.0)
    assert parse_swiglu("swiglu_clamp@10.0") == (True, 10.0)
    assert parse_swiglu("situ") == (False, 0.0)
    g = _FakeIndexStack([_FakeExl3Tensor("g0", 512, 512, 32)])
    assert EK._is_exl3_stack(g)
    assert not EK._is_exl3_stack(None)

    # Exl3ExpertMat in linear="dequant" mode (no .op) must NOT match _is_exl3_stack
    class _DequantMat:
        fmt = "exl3"
        n_experts = 2
        def get(self, e):
            return torch.zeros(4, 4)
    assert not EK._is_exl3_stack(_DequantMat())


def test_expert_stack_half_bits_slabs_and_validation():
    # K = 2.5 (trellis_w = 40 -> kb2 = 5)
    g = _FakeIndexStack([_FakeExl3Tensor(f"g{e}", 512, 512, 40, "mul1") for e in range(2)])
    u = _FakeIndexStack([_FakeExl3Tensor(f"u{e}", 512, 512, 40, "mul1") for e in range(2)])
    d = _FakeIndexStack([_FakeExl3Tensor(f"d{e}", 512, 512, 40, "mul1") for e in range(2)])
    stk = ExpertStack(EK, g, u, d, "cpu")
    assert stk.H == 512 and stk.I == 512
    assert stk.groups == [(2.5, 2.5)]
    assert stk.dec_ok is True and stk.mcg is False
    assert "g" in stk.slabs and tuple(stk.slabs["g"][0].shape) == (2, 32, 32, 40)

    # Non-half-bit trellis width (e.g. 36 -> K = 2.25) rejected cleanly before upload
    gb = _FakeIndexStack([_FakeExl3Tensor("gb", 512, 512, 36, "mul1")])
    ub = _FakeIndexStack([_FakeExl3Tensor("ub", 512, 512, 36, "mul1")])
    db = _FakeIndexStack([_FakeExl3Tensor("db", 512, 512, 36, "mul1")])
    with pytest.raises(ValueError, match="non-half-bit"):
        ExpertStack(EK, gb, ub, db, "cpu")

    # 3inst codebook (the EXL3 default): taken by the fused decode kernels (cb code 2); the prefill stack builds too, the grouped
    # prefill decides per backend (moe_prefill.supported: CUDA and gfx11.5 take every codebook)
    g3 = _FakeIndexStack([_FakeExl3Tensor("g3", 512, 512, 48, "3inst")])
    u3 = _FakeIndexStack([_FakeExl3Tensor("u3", 512, 512, 48, "3inst")])
    d3 = _FakeIndexStack([_FakeExl3Tensor("d3", 512, 512, 48, "3inst")])
    owner = type("_O", (), {"dev": "cpu"})()
    stk3 = EK.get_expert_stack(owner, g3, u3, d3, purpose="dec")
    assert stk3 is not None and stk3.cbk == 2 and stk3.mcg is False and stk3.dec_ok is True
    stk3p = EK.get_expert_stack(type("_O", (), {"dev": "cpu"})(), g3, u3, d3, purpose="prefill")
    assert stk3p is not None and stk3p.cbk == 2

    # Non-512 but 128-aligned intermediate (I=768): accepted for both purpose="dec" and purpose="prefill"
    g7 = _FakeIndexStack([_FakeExl3Tensor("g7", 512, 768, 32, "mul1")])
    u7 = _FakeIndexStack([_FakeExl3Tensor("u7", 512, 768, 32, "mul1")])
    d7 = _FakeIndexStack([_FakeExl3Tensor("d7", 768, 512, 32, "mul1")])
    stk7_dec = EK.get_expert_stack(owner, g7, u7, d7, purpose="dec")
    assert stk7_dec is not None and stk7_dec.H == 512 and stk7_dec.I == 768 and stk7_dec.dec_ok is True
    owner_pf = type("_O", (), {"dev": "cpu"})()
    stk7 = EK.get_expert_stack(owner_pf, g7, u7, d7, purpose="prefill")
    assert stk7 is not None and stk7.H == 512 and stk7.I == 768 and stk7.dec_ok is True

    # Non-128 intermediate (I=192): rejected cleanly for purpose="dec" and purpose="prefill"
    g9 = _FakeIndexStack([_FakeExl3Tensor("g9", 512, 192, 32, "mul1")])
    u9 = _FakeIndexStack([_FakeExl3Tensor("u9", 512, 192, 32, "mul1")])
    d9 = _FakeIndexStack([_FakeExl3Tensor("d9", 192, 512, 32, "mul1")])
    assert EK.get_expert_stack(owner, g9, u9, d9, purpose="dec") is None
    assert EK.get_expert_stack(owner, g9, u9, d9, purpose="prefill") is None


def test_routed_prompt_path_dtype_and_3d_shape(monkeypatch):
    # The expert-by-expert path preserves x.dtype, supports 3D [B, S, H], and enforces clamped SwiGLU + 1D sel rejection
    class _Mat:
        n_experts = 2
        def __init__(self, scale):
            self.scale = scale
        def __getitem__(self, e):
            return (self.scale, e)

    def _fake_expert_op(owner, mat, e, stk=None, proj=""):
        scale = mat.scale * (e + 1)
        return lambda xe, st: xe.float() * scale

    monkeypatch.setattr(EK, "_expert_op", _fake_expert_op)
    monkeypatch.setattr(EK, "dec_moe_supported", lambda **k: False)                    # the prompt path for any row count
    monkeypatch.setattr(EK, "grouped_dispatch", lambda *a, **k: None)
    owner = type("_O", (), {"dev": "cpu"})()
    x = torch.full((2, 3, 4), 2.0, dtype=torch.bfloat16)
    sel = torch.tensor([[[0, 1], [1, 0], [0, 1]], [[1, 0], [0, 1], [1, 0]]], dtype=torch.long)
    w = torch.full((2, 3, 2), 0.5, dtype=torch.bfloat16)
    p = RoutedKernels(StackExperts(EK, owner, (_Mat(1.0), _Mat(1.0), _Mat(0.5))), "swiglu", 1.5)
    y = run_switch(p, x, sel, w)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.isfinite(y).all()

    with pytest.raises(ValueError, match="sel.dim"):
        run_switch(p, x.reshape(-1, 4), torch.zeros(6, dtype=torch.long), torch.ones(6))


def test_hip_wmma_family_takes_a_string_device(monkeypatch):
    """cuda-glm-qwen keeps dev as the string "cuda": the HIP WMMA probe must accept it, else dec_moe_supported() swallows the
    AttributeError, says False, and every EXL3 MoE trunk on that backend loses its decode graph on HIP (Q30 Strix: eager steps)"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    calls = []

    class _Ext:
        def exl3_gemv_wmma_family(self, idx):
            calls.append(idx)
            return 2

    monkeypatch.setattr(torch.version, "hip", "7.0", raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    G._wmma_probes.clear()
    try:
        assert G.wmma_family(_Ext(), "cuda") == 2
        assert G.wmma_family(_Ext(), torch.device("cuda", 0)) == 2
        assert calls == [0]                                            # one probe per device index, cached
    finally:
        G._wmma_probes.clear()
