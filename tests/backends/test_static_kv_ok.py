"""AttnKernels.static_kv_ok: the capability a GQA draft head reads (spec/heads/mtp_gqa ensure) to preallocate its KV like the trunk does. Decided by the
layout (device, head_dim, GQA ratio, window, sinks) and the existing attention-impl switches, never by a model name or a backend class."""
import types

import pytest

pytest.importorskip("torch")
from kyojin_core.backends import attn_kernels as AK


@pytest.fixture
def be(monkeypatch):
    monkeypatch.setattr(AK, "triton_gqa", object())
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)
    return types.SimpleNamespace(dev="cuda:0", static_kv_ok=lambda *a, **k: AK.AttnKernels.static_kv_ok(b, *a, **k))


b = types.SimpleNamespace(dev="cuda:0")


@pytest.mark.parametrize("hd", (32, 64, 128, 256, 512))
def test_static_for_every_supported_layout(be, hd):
    assert be.static_kv_ok(24, 4, hd)


def test_not_static_where_attn_gqa_falls_back(be, monkeypatch):
    assert not be.static_kv_ok(24, 4, 96)                 # head_dim that is not one Triton tile
    assert not be.static_kv_ok(10, 4, 128)                # non-integral GQA ratio
    assert not be.static_kv_ok(24, 4, 128, window=4096)   # sliding window: the torch path
    assert not be.static_kv_ok(24, 4, 128, sinks=object())
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "torch")
    assert not be.static_kv_ok(24, 4, 128)


def test_not_static_off_device(monkeypatch):
    monkeypatch.setattr(AK, "triton_gqa", object())
    assert not AK.AttnKernels.static_kv_ok(types.SimpleNamespace(dev="cpu"), 24, 4, 128)
    monkeypatch.setattr(AK, "triton_gqa", None)
    assert not AK.AttnKernels.static_kv_ok(types.SimpleNamespace(dev="cuda:0"), 24, 4, 128)
