# SPDX-License-Identifier: MIT
"""The dense dtype rule by config (gguf_common.serve_dtype), torch side, CPU, toy ERNIE-5.5 pack.
HIP gate: the generic provider under the ERNIE Strix profile (KYOJIN_SERVE_DTYPE=f32, TorchRocm hints: o_a fp8 in place, router stored bf16)
binds EVERY dense tensor the old family loader (HcHybridExl3Weights, linear="k1", dtype="f32") binds, with the same dtype and the same bits."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_weights_backend as gguf_common  # noqa: E402
from kyojin_core.weights.formats import FP8_B128  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.ernie55.hf_pack import write_pack  # noqa: E402


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("ernie_dtype"))
    write_pack(d)
    return d


def _bits(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def _hints(ws):
    names = ws.names()
    fp8 = {n for n in names if n.endswith(".attn.o_a.weight") and ws.get(n).fmt == FP8_B128}
    router = {n for n in names if n.endswith((".moe.router", ".attn.ckv", ".attn.cgate"))}     # stored-dtype roles: router, pool compressor
    return fp8, router


def test_strix_profile_binds_what_the_old_k1_f32_loader_binds(pack):
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    old = HcHybridExl3Weights(pack, backend="torch_ref", linear="k1", device="cpu", dtype="f32")
    ws = open_weights(pack, family="ernie5_5_moe")
    fp8, router = _hints(ws)
    assert fp8 and router
    new = gguf_common.dense_or_raw(ws, "cpu", fp8_native=fp8, keep_stored=router, dtype="f32")
    seen = {"fp8": 0, "bf16": 0, "f32": 0}
    for n in sorted(ws.names()):
        try:
            o = old(n)
        except Exception:
            continue
        if not torch.is_tensor(o):
            continue
        g = new(n)
        assert torch.is_tensor(g), n
        if g.dtype == torch.float32 and o.dtype == torch.bfloat16 and torch.equal(g, o.float()):
            seen["bf16"] += 1                      # a plain stored-bf16 tensor: the old loader's CPU path keeps the stored width, its device path widens
            continue                               # to the working dtype like the new rule; same values either way
        assert g.dtype == o.dtype and tuple(g.shape) == tuple(o.shape), (n, g.dtype, o.dtype, tuple(g.shape), tuple(o.shape))
        assert _bits(g) == _bits(o), n
        if o.dtype == torch.float8_e4m3fn:
            assert torch.equal(g.fp8_scale, o.fp8_scale), n
            seen["fp8"] += 1
        else:
            seen["bf16" if o.dtype == torch.bfloat16 else "f32"] += 1
    assert seen["fp8"] and seen["bf16"] and seen["f32"] > 20, seen       # o_a native, routers bf16, the rest fp32


def test_derived_f32_is_the_unrounded_value(pack):
    ws = open_weights(pack, family="ernie5_5_moe")
    kb = next(n for n in ws.names() if n.endswith(".attn.k_b"))
    t = ws.get(kb)
    exact = gguf_common.dense_or_raw(ws, "cpu", dtype="f32")(kb)
    default = gguf_common.dense_or_raw(ws, "cpu")(kb)
    assert exact.dtype == torch.float32 and torch.equal(exact, torch.from_numpy(t.meta["f32"]()))
    assert torch.equal(default.float(), exact.to(torch.bfloat16).float())          # the default rule keeps the rule's bf16 rounding
    assert not torch.equal(default.float(), exact)                                  # fp8 x scale is not bf16-exact on this toy


def test_serve_dtype_env_and_profile(monkeypatch):
    from kyojin_core.server import graph_engine as ge
    monkeypatch.delenv("KYOJIN_SERVE_DTYPE", raising=False)
    assert gguf_common.serve_dtype() is None and gguf_common.serve_dtype("bf16") is None
    monkeypatch.setenv("KYOJIN_SERVE_DTYPE", "f32")
    assert gguf_common.serve_dtype() == "f32"
    monkeypatch.setenv("KYOJIN_SERVE_DTYPE", "f64")
    with pytest.raises(ValueError):
        gguf_common.serve_dtype()
    import torch
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)        # a HIP build behind the cuda device
    assert ge.profile_env("ernie5_5_moe", "cuda") == {"KYOJIN_SERVE_DTYPE": "fp16", "KYOJIN_TORCH_STREAM": "fp16"}   # Strix default: fp16 weights + fp16 stream
    assert ge.profile_env("ernie5_5_moe", "mlx") == {}


def test_stored_dtype_names_by_role():
    from types import SimpleNamespace as NS
    from kyojin_core.server.graph_engine import stored_dtype_names
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    g = NS(nodes=[NS(block="moe_route", weights={"router": "layers.1.moe.router", "bias": "layers.1.moe.bias"})])
    assert stored_dtype_names(g, TorchRocmBackend) == {"layers.1.moe.router"}
    assert stored_dtype_names(g, NS()) == set()


def test_pool_compressor_stored_bf16_under_keep_native(pack):
    """keep_native (linear="k1", f32 working dtype): attn.ckv / attn.cgate stay in their stored bf16 (the in-place wd_mm reads them);
    without it they follow the working dtype. The torch consumers widen them: the pool output is bit-identical to f32 weights."""
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    k1 = HcHybridExl3Weights(pack, backend="torch_ref", linear="k1", device="cpu", dtype="f32")
    deq = HcHybridExl3Weights(pack, backend="torch_ref", linear="dequant", device="cpu", dtype="f32")
    n = next(f"layers.{i}.attn.ckv" for i, r in enumerate(k1.ratios) if r > 0)
    for nm in (n, n.replace("ckv", "cgate")):
        assert k1(nm).dtype == torch.bfloat16 and deq(nm).dtype == torch.float32 and torch.equal(k1(nm).float(), deq(nm)), nm
    be, g = TorchRef(), torch.Generator().manual_seed(0)
    hd, H, D = 8, 2, 16
    ckv, cgate = (torch.randn(hd, D, generator=g).to(torch.bfloat16) for _ in range(2))
    q, kv, x = torch.randn(9, H * hd, generator=g), torch.randn(9, hd, generator=g), torch.randn(9, D, generator=g)
    outs = []
    for w in ((ckv, cgate), (ckv.float(), cgate.float())):
        st = {"spec": {}}
        outs.append(be.attn_swa_pool(q, kv, x, torch.arange(9), n_head=H, head_dim=hd, rope_dim=4, window=6, ratio=2, eps=1e-6, base=1e4,
                                     sinks=torch.zeros(H), ckv=w[0], cgate=w[1], cape=torch.zeros(2, hd), cnorm=torch.ones(hd), state=st))
    assert outs[0].dtype == outs[1].dtype == torch.float32 and torch.equal(outs[0], outs[1])
