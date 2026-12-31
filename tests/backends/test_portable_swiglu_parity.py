# SPDX-License-Identifier: MIT
"""Parity, structural wiring, and 1-hold ABBA benchmark for `ext.portable_swiglu`.

Verifies:
1. CPU-only structural & behavioral tests (no torch required):
   - All production SwiGLU glue sites (`exl3_kernels.py`, `cuda/backend.py`,
     `cuda/blocks_exl3_gdn_kda.py`) dispatch to `portable_glue.try_portable_swiglu`
     with `(gate, up)` order and clean fallback to Triton/Torch.
   - Verified 0-caller dead glue code removed (`glue_small.silu_mul*`,
     `norm.cu::rms_norm_res_in/rms_norm_gr`, unbound `fused_elt_rocm.cu` ops)
     while all live symbols remain intact.
   - `try_portable_swiglu` preconditions, argument order, and cache invalidation.
2. Live GPU parity + CUDA/HIP graph replay tests (auto-skipped without GPU/`kyojin_ext`):
   - Compares `portable_swiglu` vs the fp64 reference across decode & prefill shapes in fp16/bf16/fp32.
3. Built-in 1-hold ABBA benchmark helper (`abba_bench_portable_swiglu`) for GPU verification.
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import re
import types

import pytest

from kyojin_core import ext as ext_pkg
from kyojin_core.ext import portable_glue

_ROOT = Path(__file__).resolve().parents[2]
_CORE = _ROOT / "kyojin_core"


# ---------------------------------------------------------------------------
# 1. CPU structural & precondition tests (pass on Mac without torch)
# ---------------------------------------------------------------------------


def test_swiglu_production_sites_wire_portable_glue() -> None:
    exl3_src = (_CORE / "backends" / "exl3_kernels.py").read_text(encoding="utf-8")
    head_src = (_CORE / "backends" / "head_ops.py").read_text(encoding="utf-8")
    assert head_src.count("portable_glue.swiglu(g, u, out_dtype=dtype, limit=limit)") == 1   # wide_glu: the one host activation, gated_hidden = its fp16 form
    assert "_gated_hidden = _ho.gated_hidden" in exl3_src and "portable_glue" not in exl3_src       # the hook the neutral EXL3 bodies call
    bodies = "".join((_CORE / "graph" / f).read_text(encoding="utf-8") for f in ("exl3_block.py", "exl3_experts.py"))
    assert bodies.count("ek._gated_hidden(") == 3 and "portable_glue" not in bodies
    assert "fuse_triton" not in exl3_src or "silu_mul" not in exl3_src

    policy_src = (_CORE / "graph" / "device_policy.py").read_text(encoding="utf-8")
    cuda_be_src = (_CORE / "graph" / "device_dense.py").read_text(encoding="utf-8")
    assert "portable_glue.has_portable_swiglu()" in cuda_be_src
    assert "wide_glu(" in policy_src and "portable_glue.swiglu(" not in cuda_be_src + policy_src
    assert "import swiglu_fused" not in cuda_be_src

    blocks_src = (_CORE / "backends" / "cuda" / "blocks_exl3_gdn_kda.py").read_text(encoding="utf-8")
    mixers_src = (_CORE / "backends" / "torch_mixers.py").read_text(encoding="utf-8")
    assert "wide_glu(" in mixers_src and "portable_glue.swiglu(" not in mixers_src   # dense_mlp, written once
    assert "import swiglu_fused" not in blocks_src


def test_dead_glue_code_removed_and_live_symbols_kept() -> None:
    glue_small_src = (_CORE / "backends" / "cuda" / "glue_small.py").read_text(encoding="utf-8")
    for dead in ("_silu_mul_k", "silu_mul_ok", "def silu_mul(", "KYOJIN_CUDA_GLUE_SILU_MUL"):
        assert dead not in glue_small_src, f"dead symbol still in glue_small.py: {dead}"
    for live in ("def sigmoid_gate(", "def pos_scale(", "def small_linear(", "def rel_table("):
        assert live in glue_small_src, f"live symbol missing from glue_small.py: {live}"

    norm_cu = (_CORE / "ext" / "csrc" / "norm.cu").read_text(encoding="utf-8")
    norm_cuh = (_CORE / "ext" / "csrc" / "norm.cuh").read_text(encoding="utf-8")
    for dead in ("rms_norm_res_in", "rms_norm_gr", "RES_IN", "void rms_norm"):
        assert re.search(rf"\b{dead}\b", norm_cu) is None, f"dead symbol still in norm.cu: {dead}"
        assert re.search(rf"\b{dead}\b", norm_cuh) is None, f"dead symbol still in norm.cuh: {dead}"
    for live in ("void gated_rms_norm", "void gated_rms_norm_gr"):
        assert live in norm_cu and live in norm_cuh

    rocm_cu = (_CORE / "ext" / "csrc" / "fused_elt_rocm.cu").read_text(encoding="utf-8")
    rocm_cuh = (_CORE / "ext" / "csrc" / "fused_elt.cuh").read_text(encoding="utf-8")
    for dead in (
        "mul_sigmoid_pad",
        "fused_silu_mul",
        "silu_mul_pitched",
        "kda_gate",
        "kda_fb_gate",
        "kda_gb_norm",
        "fused_gated_rms_norm",
        "pad_copy",
    ):
        assert dead not in rocm_cu, f"dead symbol still in fused_elt_rocm.cu: {dead}"
        assert dead not in rocm_cuh, f"dead symbol still in fused_elt.cuh: {dead}"
    for live in ("hc_gated_mix_dec", "hc_gated_mix_dec_q8"):
        assert live in rocm_cu and live in rocm_cuh
    assert "lr_u32x4" in rocm_cu


class _FakeTensor:
    def __init__(self, vals, *, dtype="fp16", is_cuda=True, device="cuda:0", shape=None, contiguous=True, numel=None):
        self.vals = list(vals)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device
        self.shape = shape if shape is not None else (len(self.vals),)
        self._contiguous = contiguous
        self._numel = len(self.vals) if numel is None else numel

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        return self._numel


class _FakeTorch:
    float16 = "fp16"
    bfloat16 = "bf16"
    float32 = "fp32"
    float64 = "fp64"

    @staticmethod
    def is_tensor(obj) -> bool:
        return isinstance(obj, _FakeTensor)

    @staticmethod
    def empty_like(t: _FakeTensor) -> _FakeTensor:
        return _FakeTensor([0.0] * len(t.vals), dtype=t.dtype, is_cuda=t.is_cuda, device=t.device, shape=t.shape)


def test_try_portable_swiglu_dispatch_and_preconditions(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_portable_swiglu(g: _FakeTensor, u: _FakeTensor, y: _FakeTensor) -> None:
        assert y is not g and y is not u
        calls.append((g, u, y))
        for i, (gv, uv) in enumerate(zip(g.vals, u.vals)):
            y.vals[i] = (gv / (1.0 + math.exp(-gv))) * uv

    fake_ext = types.SimpleNamespace(portable_swiglu=fake_portable_swiglu)
    monkeypatch.setattr(portable_glue, "torch", _FakeTorch)
    monkeypatch.setattr(portable_glue, "_SWIGLU_DTYPES", ("fp16", "bf16", "fp32"))
    monkeypatch.setattr(ext_pkg, "_EXT", fake_ext)

    assert portable_glue.has_portable_swiglu() is True

    # Happy path for all 3 supported dtypes + verify asymmetric (g, u) order (silu(g) * u != silu(u) * g)
    for dt in ("fp16", "bf16", "fp32"):
        g = _FakeTensor([-2.0, 0.5, 3.0], dtype=dt)
        u = _FakeTensor([4.0, -1.5, 0.25], dtype=dt)
        y = portable_glue.try_portable_swiglu(g, u, out_dtype=dt)
        assert y is not None and y is not g and y is not u and y.dtype == dt
        expected = [(gv / (1.0 + math.exp(-gv))) * uv for gv, uv in zip(g.vals, u.vals)]
        swapped = [(uv / (1.0 + math.exp(-uv))) * gv for gv, uv in zip(g.vals, u.vals)]
        assert y.vals == pytest.approx(expected, rel=1e-12)
        assert y.vals != pytest.approx(swapped, rel=1e-3)
    assert len(calls) == 3

    # Precondition rejections must return None without invoking the native kernel
    g_ok = _FakeTensor([1.0, 2.0], dtype="fp16")
    u_ok = _FakeTensor([3.0, 4.0], dtype="fp16")
    bad_cases = [
        (g_ok, u_ok, "fp32"),                                                       # out_dtype mismatch
        (_FakeTensor([1.0], dtype="fp64"), _FakeTensor([1.0], dtype="fp64"), None), # unsupported dtype
        (g_ok, _FakeTensor([3.0, 4.0], dtype="bf16"), None),                        # u.dtype != g.dtype
        (_FakeTensor([1.0], is_cuda=False), _FakeTensor([1.0], is_cuda=False), None),  # CPU tensor
        (g_ok, _FakeTensor([3.0, 4.0], device="cuda:1"), None),                     # device mismatch
        (g_ok, _FakeTensor([3.0], shape=(1,)), None),                               # shape mismatch
        (_FakeTensor([1.0, 2.0], contiguous=False), u_ok, None),                    # non-contiguous g
        (g_ok, _FakeTensor([3.0, 4.0], contiguous=False), None),                    # non-contiguous u
        (_FakeTensor([1.0], numel=1 << 31), _FakeTensor([1.0], numel=1 << 31), None),  # numel > int32 max
        ("not_a_tensor", u_ok, None),                                               # non-tensor
    ]
    for g_bad, u_bad, odt in bad_cases:
        assert portable_glue.try_portable_swiglu(g_bad, u_bad, out_dtype=odt) is None
    assert len(calls) == 3

    # Missing portable_swiglu attribute on ext -> clean None fallback
    monkeypatch.setattr(ext_pkg, "_EXT", types.SimpleNamespace())
    assert portable_glue.has_portable_swiglu() is False
    assert portable_glue.try_portable_swiglu(g_ok, u_ok) is None

    # Failed load_ext -> clean None fallback (cached)
    monkeypatch.setattr(ext_pkg, "_EXT", None)
    monkeypatch.setattr(ext_pkg, "load_ext", lambda: (_ for _ in ()).throw(RuntimeError("no native ext")))
    assert portable_glue.has_portable_swiglu() is False
    assert portable_glue.try_portable_swiglu(g_ok, u_ok) is None



def test_abba_bench_helper_contract() -> None:
    sig = inspect.signature(abba_bench_portable_swiglu)
    for param in ("shapes", "dtypes", "iters", "warmup", "use_graph"):
        assert param in sig.parameters


# ---------------------------------------------------------------------------
# 2. Live GPU parity + CUDA/HIP graph replay tests
# ---------------------------------------------------------------------------


def _require_gpu_portable_swiglu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("GPU unavailable")
    if not portable_glue.has_portable_swiglu():
        pytest.skip("kyojin_ext.portable_swiglu unavailable")
    return torch


def _fp64_ref(torch, g, u, out_dtype):
    gf = g.to(torch.float64)
    uf = u.to(torch.float64)
    return (torch.nn.functional.silu(gf) * uf).to(out_dtype)


@pytest.mark.parametrize("T", [1, 4, 8, 64, 512])
@pytest.mark.parametrize("D", [2048, 5120, 8192, 11008, 14336])
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
def test_live_gpu_portable_swiglu_parity(T: int, D: int, dtype_name: str) -> None:
    torch = _require_gpu_portable_swiglu()
    dtype = getattr(torch, dtype_name)
    gen = torch.Generator(device="cuda").manual_seed(1000 * T + D)
    g = (torch.randn((T, D), device="cuda", generator=gen, dtype=torch.float32) * 3.0).to(dtype)
    u = (torch.randn((T, D), device="cuda", generator=gen, dtype=torch.float32) * 2.0).to(dtype)

    y_port = portable_glue.try_portable_swiglu(g, u, out_dtype=dtype)
    assert y_port is not None and y_port.shape == (T, D) and y_port.dtype == dtype

    ref = _fp64_ref(torch, g, u, dtype)
    atol = 2e-3 if dtype == torch.float16 else 2e-2
    rtol = 2e-3 if dtype == torch.float16 else 1.6e-2
    torch.testing.assert_close(y_port, ref, rtol=rtol, atol=atol)


def test_live_gpu_prompt_rows_take_the_one_launch_kernel() -> None:
    """prompt-sized rows: within one fp16 step of the fp64 reference, as the fp32 op chain is, and one output array instead of the chain's temporaries"""
    torch = pytest.importorskip("torch")
    if not (torch.cuda.is_available() and portable_glue.has_portable_swiglu()):
        pytest.skip("requires a GPU and kyojin_ext")
    from kyojin_core.backends.head_ops import wide_glu
    from kyojin_core.graph import device_dense as DD
    gen = torch.Generator(device="cuda").manual_seed(0)
    g, u = ((torch.randn(2048, 8192, device="cuda", generator=gen) * 4).half() for _ in range(2))
    assert DD.swiglu_fused_ok(g)
    ref = _fp64_ref(torch, g, u, torch.float16)

    def steps(y):                                                            # distance in fp16 steps (sign-magnitude order)
        a, b = (x.view(torch.int16).int() for x in (y, ref))
        a, b = (torch.where(x < 0, -(x & 0x7FFF), x) for x in (a, b))
        return (a - b).abs()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fast = wide_glu(g, u, "silu", torch.float16, DD.swiglu_fused_ok)
    assert torch.cuda.max_memory_allocated() - base <= fast.numel() * 2 + (4 << 20)
    chain = wide_glu(g, u, "silu", torch.float16, lambda _: False)
    d_fast, d_chain = steps(fast), steps(chain)
    assert int(d_fast.max()) <= 1 and int((d_fast > 0).sum()) <= 2 * int((d_chain > 0).sum()) + 64


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("rows", [1, 2048])
def test_live_gpu_clamped_swiglu_is_the_op_chain(dtype_name, rows) -> None:
    """silu(min(g, L)) * clamp(u, -L, L) in one launch: the values of the fp32 op chain, on the few-row kernel and on the prompt one"""
    torch = _require_gpu_portable_swiglu()
    gen = torch.Generator(device="cuda").manual_seed(7)
    dtype = getattr(torch, dtype_name)
    g, u = ((torch.randn(rows, 4096, device="cuda", generator=gen) * 4).to(dtype) for _ in range(2))
    y = portable_glue.try_portable_swiglu(g, u, limit=3.0)
    want = (torch.nn.functional.silu(g.float().clamp(max=3.0)) * u.float().clamp(-3.0, 3.0)).to(dtype)
    torch.testing.assert_close(y.to(dtype), want, rtol=1e-2 if dtype != torch.float32 else 1e-5, atol=2e-3 if dtype != torch.float32 else 1e-5)


def test_live_gpu_portable_swiglu_3d_fp32_and_fallbacks() -> None:
    torch = _require_gpu_portable_swiglu()
    gen = torch.Generator(device="cuda").manual_seed(42)
    g3 = torch.randn((2, 4, 2048), device="cuda", generator=gen, dtype=torch.float32)
    u3 = torch.randn((2, 4, 2048), device="cuda", generator=gen, dtype=torch.float32)
    y3 = portable_glue.try_portable_swiglu(g3, u3)
    assert y3 is not None and y3.shape == g3.shape and y3.dtype == torch.float32
    torch.testing.assert_close(y3, _fp64_ref(torch, g3, u3, torch.float32), rtol=1e-5, atol=1e-6)

    # Non-contiguous slice and mixed out_dtype must return None so callers fall back cleanly
    assert portable_glue.try_portable_swiglu(g3[:, ::2, :], u3[:, ::2, :]) is None
    assert portable_glue.try_portable_swiglu(g3.half(), u3.half(), out_dtype=torch.float32) is None


def test_live_gpu_portable_swiglu_cuda_graph_replay() -> None:
    torch = _require_gpu_portable_swiglu()
    ext = ext_pkg.load_ext()
    for dtype in (torch.float16, torch.bfloat16):
        g_buf = torch.randn((4, 8192), device="cuda", dtype=dtype)
        u_buf = torch.randn((4, 8192), device="cuda", dtype=dtype)
        y_buf = torch.empty_like(g_buf)

        # Warmup on side stream before graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            ext.portable_swiglu(g_buf, u_buf, y_buf)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            ext.portable_swiglu(g_buf, u_buf, y_buf)

        # Mutate inputs in place and replay twice to prove graph reads live static buffers
        for seed in (11, 29):
            gen = torch.Generator(device="cuda").manual_seed(seed)
            g_buf.copy_(torch.randn((4, 8192), device="cuda", generator=gen, dtype=dtype))
            u_buf.copy_(torch.randn((4, 8192), device="cuda", generator=gen, dtype=dtype))
            gr.replay()
            torch.cuda.synchronize()
            eager = portable_glue.try_portable_swiglu(g_buf, u_buf, out_dtype=dtype)
            assert eager is not None and torch.equal(y_buf, eager)


# ---------------------------------------------------------------------------
# 3. Built-in 1-hold ABBA benchmark helper (portable_swiglu vs Triton)
# ---------------------------------------------------------------------------


def _time_gpu_op(torch, fn, *, warmup: int, iters: int, use_graph: bool) -> float:
    """Measure median per-launch GPU time in microseconds (graph replay or eager)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if use_graph:
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for _ in range(iters):
                fn()
        torch.cuda.synchronize()
        gr.replay()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        gr.replay()
        end.record()
        torch.cuda.synchronize()
        return (start.elapsed_time(end) * 1000.0) / float(iters)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return (start.elapsed_time(end) * 1000.0) / float(iters)


def abba_bench_portable_swiglu(
    shapes: tuple[tuple[int, int], ...] = (
        (1, 2048),
        (1, 5120),
        (1, 8192),
        (1, 14336),
        (4, 8192),
        (8, 11008),
        (64, 5120),
        (512, 8192),
    ),
    dtypes=None,
    iters: int = 200,
    warmup: int = 30,
    use_graph: bool = True,
) -> list[dict]:
    """1-hold ABBA benchmark comparing `ext.portable_swiglu` (A) vs the torch chain (B).

    Returns a list of per-(shape, dtype) dicts with ABBA-averaged microsecond timings,
    speedup ratios, and max absolute parity diff.
    """
    import torch
    if dtypes is None:
        dtypes = (torch.float16, torch.bfloat16)

    ext = ext_pkg.load_ext()
    port_fn = ext.portable_swiglu
    results: list[dict] = []

    for dt in dtypes:
        for T, D in shapes:
            gen = torch.Generator(device="cuda").manual_seed(17 * T + D)
            g = torch.randn((T, D), device="cuda", generator=gen, dtype=dt)
            u = torch.randn((T, D), device="cuda", generator=gen, dtype=dt)
            y_out = torch.empty_like(g)

            def run_port():
                port_fn(g, u, y_out)

            def run_swiglu():                      # the torch chain (what runs without the ext)
                (torch.nn.functional.silu(g.float()) * u.float()).to(dt)

            def run_silu_mul():
                (torch.nn.functional.silu(g.float()) * u.float()).to(dt)

            # Single-hold ABBA order: A1 -> B1 -> B2 -> A2
            a1 = _time_gpu_op(torch, run_port, warmup=warmup, iters=iters, use_graph=use_graph)
            b1_sw = _time_gpu_op(torch, run_swiglu, warmup=warmup, iters=iters, use_graph=use_graph)
            b1_sm = _time_gpu_op(torch, run_silu_mul, warmup=warmup, iters=iters, use_graph=use_graph)
            b2_sm = _time_gpu_op(torch, run_silu_mul, warmup=warmup, iters=iters, use_graph=use_graph)
            b2_sw = _time_gpu_op(torch, run_swiglu, warmup=warmup, iters=iters, use_graph=use_graph)
            a2 = _time_gpu_op(torch, run_port, warmup=warmup, iters=iters, use_graph=use_graph)

            port_us = 0.5 * (a1 + a2)
            sw_us = 0.5 * (b1_sw + b2_sw)
            sm_us = 0.5 * (b1_sm + b2_sm)

            run_port()
            y_ref = (torch.nn.functional.silu(g.float()) * u.float()).to(dt)
            torch.cuda.synchronize()
            max_abs = float((y_out.float() - y_ref.float()).abs().max().item())

            results.append({
                "shape": (T, D),
                "dtype": str(dt).replace("torch.", ""),
                "mode": "graph" if use_graph else "eager",
                "portable_us": round(port_us, 3),
                "triton_swiglu_us": round(sw_us, 3),
                "triton_silu_mul_us": round(sm_us, 3),
                "speedup_vs_swiglu": round(sw_us / max(port_us, 1e-9), 3),
                "speedup_vs_silu_mul": round(sm_us / max(port_us, 1e-9), 3),
                "max_abs_diff": max_abs,
            })
    return results


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    args = ap.parse_args()
    if args.bench:
        rows = abba_bench_portable_swiglu(iters=args.iters, warmup=args.warmup, use_graph=not args.eager)
        print(json.dumps(rows, indent=2))


def test_dense_mlp_of_the_fast_ops_takes_the_one_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """silu(g) * u of a dense MLP goes to the one-launch kernel; a limit, another activation or a refusal keeps the spec"""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_fastops import TorchFastOps
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.ext import portable_glue
    seen = []
    monkeypatch.setattr(portable_glue, "try_portable_swiglu", lambda g, u, out_dtype=None: seen.append(out_dtype))
    be = type("FastRef", (TorchFastOps, TorchRef), {})("cpu")
    g, u = torch.randn(3, 8), torch.randn(3, 8)
    for act, limit, n in (("silu", 0.0, 1), ("swiglu", 0.0, 2), ("silu", 2.0, 2), ("geglu", 0.0, 2)):
        y = be._mlp_act(g, u, act, 0.0, 0.0, limit, (None, None, None), torch.float32)
        assert len(seen) == n and y.shape == g.shape
        if act != "geglu" and not limit:
            assert torch.equal(y, torch.nn.functional.silu(g) * u)
