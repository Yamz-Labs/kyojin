"""KYOJIN_TORCH_STREAM: 16-bit residual stream helpers (CPU)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_ref as tr


def test_stream_dtype_auto_and_knobs(monkeypatch):
    monkeypatch.delenv("KYOJIN_TORCH_STREAM", raising=False)
    assert tr.stream_dtype(torch.device("cpu")) == torch.float32
    assert tr.stream_dtype(torch.device("cuda")) == torch.float16
    monkeypatch.setenv("KYOJIN_TORCH_STREAM", "fp16")
    assert tr.stream_dtype(torch.device("cpu")) == torch.float16
    monkeypatch.setenv("KYOJIN_TORCH_STREAM", "bf16")
    assert tr.stream_dtype(torch.device("cuda")) == torch.bfloat16
    monkeypatch.setenv("KYOJIN_TORCH_STREAM", "fp32")
    assert tr.stream_dtype(torch.device("cuda")) == torch.float32


def test_rms_fp16_accumulates_in_fp32():
    x = (torch.randn(4, 4096) * 300).half()
    y = tr._BM.rms_norm(tr._O, x, None, 1e-6, cast_f32=True)
    ref = tr._BM.rms_norm(tr._O, x.float(), None, 1e-6, cast_f32=True).half()
    assert y.dtype == torch.float16 and torch.equal(y, ref)


def test_hc_residual_keeps_stream_16bit():
    be = tr.TorchRef("cpu")
    x = torch.randn(3, 4, 64).half(); post = torch.rand(3, 4); out = torch.randn(3, 64)
    y = be.hc_residual(x, post, out)
    assert y.dtype == torch.float16
    ref = (x.float() + post[:, :, None] * out[:, None, :]).half()
    assert torch.equal(y, ref)
