"""Generic CUDA-backend glue (CPU-checkable parts): the cached fp32 / offset norm weight, the GGUF dense_mlp routed to the one-launch swiglu, the softmax E=256 router
inside route_ok. The GPU kernels themselves are A/B'd on a card; here: same values, one computation per weight, same dtypes, kill switches."""
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
BK = pytest.importorskip("kyojin_core.backends.cuda.backend")
from kyojin_core.graph import device_dense as DD  # noqa: E402
from kyojin_core.graph.weight_cache import cast_weight  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


def f32_weight(cache, w, offset=None):
    return cast_weight(get_ops("torch"), cache, w, "float32", offset)


def test_f32_weight_cached_once_and_exact():
    c = {}
    w = torch.randn(64, dtype=torch.float16)
    a = f32_weight(c, w, 1.0)
    assert torch.equal(a, w.float() + 1.0) and a.dtype == torch.float32
    assert f32_weight(c, w, 1.0) is a                      # second call: no new tensor
    assert f32_weight(c, w, 0.5) is not a and len(c) == 2   # the offset is part of the key
    w.add_(1.0)                                                 # in-place update bumps _version: recomputed, never stale
    b = f32_weight(c, w, 1.0)
    assert b is not a and torch.equal(b, w.float() + 1.0)


def test_f32_weight_fp32_no_offset_is_identity_and_bf16_ok():
    c = {}
    w = torch.randn(8)
    assert f32_weight(c, w) is w and not c
    wb = torch.randn(8).bfloat16()
    assert torch.equal(f32_weight(c, wb), wb.float())


def test_f32_weight_same_address_other_tensor_not_aliased():
    c = {}
    w1 = torch.ones(4)
    y1 = f32_weight(c, w1, 1.0)
    del w1
    w2 = torch.zeros(4)
    assert torch.equal(f32_weight(c, w2, 1.0), torch.ones(4)) and torch.equal(y1, torch.full((4,), 2.0))


def _backend(dtype_out):
    be = object.__new__(BK.CudaBackend)
    mats = {}

    def linear(x, weight):
        return (x.float() @ mats[weight.name].T).to(dtype_out if weight.name != "down" else x.dtype)
    be.linear = linear
    return be, mats


def _fake_swiglu(monkeypatch, calls: list):
    """portable_glue.swiglu with the kernel's arithmetic (fp32 silu(g) * u, clamped when limit > 0, one rounding to out_dtype), recording each launch"""
    from kyojin_core.ext import portable_glue

    def swiglu(g, u, out_dtype=torch.float16, limit=0.0):
        calls.append((out_dtype, limit))
        g, u = g.float(), u.float()
        if limit:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        return (torch.nn.functional.silu(g) * u).to(out_dtype)
    monkeypatch.setattr(portable_glue, "swiglu", swiglu)


@pytest.mark.parametrize("xdt", [torch.float16, torch.float32])
@pytest.mark.parametrize("lin_dt", [torch.float16, torch.float32])
def test_dense_mlp_gguf_fused_matches_chain(monkeypatch, xdt, lin_dt):
    torch.manual_seed(0)
    be, mats = _backend(lin_dt)
    mats["gate"], mats["up"], mats["down"] = torch.randn(32, 16), torch.randn(32, 16), torch.randn(16, 32)
    gate, up, down = (SimpleNamespace(name=n, fmt="q4_k") for n in ("gate", "up", "down"))
    x = torch.randn(3, 16).to(xdt)
    calls = []

    _fake_swiglu(monkeypatch, calls)
    monkeypatch.setattr(DD, "swiglu_fused_ok", lambda g: True)
    y_fused = be.dense_mlp(x, act="silu", gate=gate, up=up, down=down)
    assert calls == [(xdt, 0.0)]                                # one launch, output in the stream dtype (as the old `.to(x.dtype)`)
    monkeypatch.setattr(DD, "swiglu_fused_ok", lambda g: False)
    y_chain = be.dense_mlp(x, act="silu", gate=gate, up=up, down=down)
    assert y_fused.dtype == y_chain.dtype and torch.equal(y_fused, y_chain)
    assert len(calls) == 1


@pytest.mark.parametrize("xdt", [torch.float16, torch.float32])
def test_dense_mlp_clamped_swiglu_is_one_launch_and_matches_the_chain(monkeypatch, xdt):
    torch.manual_seed(1)
    be, mats = _backend(torch.float32)
    mats["gate"], mats["up"], mats["down"] = torch.randn(32, 16) * 4, torch.randn(32, 16) * 4, torch.randn(16, 32)
    gate, up, down = (SimpleNamespace(name=n, fmt="q4_k") for n in ("gate", "up", "down"))
    x, calls = torch.randn(3, 16).to(xdt), []
    _fake_swiglu(monkeypatch, calls)
    monkeypatch.setattr(DD, "swiglu_fused_ok", lambda g: True)
    y_fused = be.dense_mlp(x, act="silu", gate=gate, up=up, down=down, limit=7.0)
    monkeypatch.setattr(DD, "swiglu_fused_ok", lambda g: False)
    y_chain = be.dense_mlp(x, act="silu", gate=gate, up=up, down=down, limit=7.0)
    y_free = be.dense_mlp(x, act="silu", gate=gate, up=up, down=down)
    assert calls == [(xdt, 7.0)] and torch.equal(y_fused, y_chain) and not torch.equal(y_fused, y_free)      # the clamp is taken, and bites


def test_dense_mlp_geglu_and_situ_with_beta_keep_the_chain(monkeypatch):
    be, mats = _backend(torch.float32)
    mats["gate"], mats["up"], mats["down"] = torch.randn(8, 4), torch.randn(8, 4), torch.randn(4, 8)
    gate, up, down = (SimpleNamespace(name=n, fmt="q4_k") for n in ("gate", "up", "down"))
    monkeypatch.setattr(DD, "swiglu_fused_ok", lambda g: (_ for _ in ()).throw(AssertionError("fused path must not be asked")))
    x = torch.randn(2, 4)
    be.dense_mlp(x, act="geglu", gate=gate, up=up, down=down)
    be.dense_mlp(x, act="situ", gate=gate, up=up, down=down, beta=1.0)


def test_swiglu_fused_ok_needs_cuda():
    g = torch.randn(2, 2)
    assert DD.swiglu_fused_ok(g) is False                      # CPU tensor


def test_swiglu_entry_falls_back_to_the_same_arithmetic_without_the_ext():
    from kyojin_core.ext import portable_glue
    g, u = torch.randn(3, 8), torch.randn(3, 8)
    y = portable_glue.swiglu(g, u, out_dtype=torch.float16)         # CPU tensors: the portable path declines, the torch chain answers
    assert y.dtype == torch.float16 and torch.equal(y, (torch.nn.functional.silu(g) * u).to(torch.float16))


def test_softmax_e256_router_is_in_route_ok():
    pytest.importorskip("triton")
    from kyojin_core.backends import route_triton as rt
    assert rt.route_ok("softmax", 8, 256, 1.0)                  # Qwen3.5-MoE: already the one-launch route, not the 8-op torch chain


def test_rmsnorm_offset_weight_is_computed_once_per_weight():
    be = object.__new__(BK.CudaBackend)
    seen = []
    be.fast = SimpleNamespace(rmsnorm=lambda x, *, eps, weight, split, head_dim, scale: seen.append(weight) or x)
    w = torch.randn(16, dtype=torch.float16)
    x = torch.randn(1, 16)
    for _ in range(3):
        be.rmsnorm(x, eps=1e-6, weight=w, weight_offset=1.0)
    assert seen[0] is seen[1] is seen[2] and torch.equal(seen[0], w.float() + 1.0)


def test_cuda_registration_is_the_backend_class():
    from kyojin_core import backend as BE
    assert BE._REGISTRY["cuda"] is BK.CudaBackend


def test_stored_weight_lm_head_runs_an_exl3_weight_on_the_backends_linear(monkeypatch):
    from tools.head_kl_gate import _backend
    be, seen = _backend("cpu"), []
    monkeypatch.setattr(be, "linear", lambda x, *, weight, bias=None: seen.append(weight) or x, raising=False)
    w = SimpleNamespace(fmt="exl3")
    be.lm_head(torch.ones(1, 4), vocab=4, softcap=0.0, weight=w)
    assert seen == [w]
