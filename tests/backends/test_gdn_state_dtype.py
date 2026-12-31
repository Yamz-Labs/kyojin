"""the CUDA GDN recurrent state is stored in bf16 (V1 EXL3_GDN_STATE_BF16) for 128 x 128 heads only, fp32 elsewhere."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as BQ


@pytest.mark.parametrize("cuda,hip,dk,dv,want", [
    ("12.4", None, 128, 128, torch.bfloat16),      # CUDA: bf16
    ("12.4", None, 64, 128, torch.float32),        # other head dims keep fp32 (the bf16 kernels are 128 x 128 only)
    ("12.4", None, 128, 256, torch.float32),
    (None, "6.4", 128, 128, torch.float32),        # ROCm: fp32
    (None, None, 128, 128, torch.float32),         # CPU build
])
def test_gdn_state_dtype(monkeypatch, cuda, hip, dk, dv, want):
    monkeypatch.setattr(torch.version, "cuda", cuda, raising=False)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    assert BQ.gdn_state_dtype(dk, dv) == want
