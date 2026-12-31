#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""TileLang feasibility spike for Kyojin V2/V2.1 Tier 3 matrix-unit kernels.

Evaluates whether TileLang is viable for dense fp16 GEMM and causal fp16
FlashAttention prefill across Kyojin's three target matrix-unit backends:
  - NVIDIA Ampere (`sm_86`, mma.sync + cp.async)
  - AMD Strix Halo RDNA 3.5 (`gfx1151`, wave32 WMMA)
  - Apple Silicon Metal 3/4 (`apple-metal`, simdgroup / cooperative matmul2d)

Usage:
    python tools/tilelang_spike.py --check [--json]
    python tools/tilelang_spike.py --bench gemm|flash|all [--json]
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as importlib_metadata
import json
import math
import platform
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION = 1

DEFAULT_GEMM_M: Tuple[int, ...] = (1, 16, 128, 1024)
DEFAULT_GEMM_K = 4096
DEFAULT_GEMM_N = 4096

DEFAULT_FLASH_B = 1
DEFAULT_FLASH_H = 32
DEFAULT_FLASH_T = 2048
DEFAULT_FLASH_D = 128

TARGET_COMPATIBILITY: Dict[str, Dict[str, Any]] = {
    "sm_86": {
        "backend": "cuda",
        "vendor": "NVIDIA",
        "matrix_unit": "mma.sync.m16n8k16 + cp.async",
        "tilelang_target": "cuda",
        "maturity": "mature",
        "dense_fp16_gemm": "supported",
        "flash_prefill_fp16": "supported",
        "quant_int4_nvfp4_exl3": "partial (INT4 weight-only; no hardware FP4 on sm_86; no EXL3 trellis / GGUF k-quant)",
        "caveats": [
            "Guard off Hopper/Ada-only features (WGMMA, TMA, SM89 FP8) when compiling for sm_86.",
            "cuBLASLt (ltune) already tracks hardware peak for large dense fp16 GEMM.",
        ],
    },
    "gfx1151": {
        "backend": "rocm",
        "vendor": "AMD",
        "matrix_unit": "wave32 v_wmma_f32_16x16x16_f16 (RDNA 3.5)",
        "tilelang_target": "hip",
        "maturity": "experimental",
        "dense_fp16_gemm": "experimental (tilelang>=0.1.10 WMMAIntrinEmitter)",
        "flash_prefill_fp16": "experimental (unproven vs CK fmha / hand WMMA on RDNA 3.5)",
        "quant_int4_nvfp4_exl3": "unsupported for Kyojin formats (no EXL3 trellis, GGUF k-quant, or int8 WMMA iu8 proof)",
        "caveats": [
            "RDNA 3.5 target is much younger than CDNA MI300X (gfx942); requires ROCm/HIP + LLVM toolchain.",
            "Wave32 half-wave A/B duplication and 40 CU / small L2 make register pressure critical.",
        ],
    },
    "apple-metal": {
        "backend": "mlx",
        "vendor": "Apple",
        "matrix_unit": "Metal 3.1 simdgroup_matrix / Metal 4 NAX cooperative matmul2d",
        "tilelang_target": "metal",
        "maturity": "experimental",
        "dense_fp16_gemm": "experimental (M5 dev branch reported 101-112% of MLX)",
        "flash_prefill_fp16": "unverified (no production Metal FlashAttention parity)",
        "quant_int4_nvfp4_exl3": "unsupported (no hardware FP4; no EXL3/GGUF/NAX quant-fused kernels)",
        "caveats": [
            "Pulls PyTorch + Apache TVM FFI runtime; Kyojin Mac venv is pure MLX with no torch or tvm.",
            "Zero-copy MLX array launch path is not production-verified.",
            "First-run MSL JIT compilation adds hundreds of ms to multi-second latency per shape.",
        ],
    },
}

ARCHITECTURE_RECOMMENDATION: Dict[str, Any] = {
    "v2_decision": "NO_SWAP",
    "v2_summary": (
        "Do NOT adopt TileLang in Kyojin V2. Keep the 3-tier unified kernel "
        "architecture (Tier 1 gpu_port.h C++14, Tier 2 Triton for CUDA+ROCm, "
        "Tier 3 per-machine matrix-unit specialists behind tune.core.Op)."
    ),
    "v2_1_revisit_triggers": [
        "Stable PyPI wheel availability without custom TVM source builds on ROCm gfx1151 and macOS arm64.",
        "Verified zero-copy MLX array interop (without pulling PyTorch into the Mac MLX runtime).",
        "Measured gfx1151 WMMA FlashAttention prefill parity (>= CK fmha) and dense GEMM parity (>= rocBLAS/cuBLASLt).",
        "Acceptable persistent JIT cache cold-start latency for dynamic prefill shapes.",
    ],
}


def _pkg_version(name: str) -> Optional[str]:
    """Return installed distribution version or None without importing GPU runtimes."""
    try:
        return importlib_metadata.version(name)
    except importlib_metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _try_import(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def classify_target_arch(backend: str, raw_arch: Optional[str]) -> Optional[str]:
    """Normalize detected GPU arch string to Kyojin target keys when possible."""
    if backend == "mlx":
        return "apple-metal"
    if not raw_arch:
        return None
    low = raw_arch.lower().split(":")[0].strip()
    if low.startswith("sm_"):
        return low
    if low.startswith("gfx"):
        return low
    if "apple" in low or "metal" in low:
        return "apple-metal"
    return low


def probe_environment(
    import_fn: Callable[[str], Any] = _try_import,
    version_fn: Callable[[str], Optional[str]] = _pkg_version,
) -> Dict[str, Any]:
    """Inspect host OS, Python, backend, GPU arch, and TileLang/runtime versions."""
    versions: Dict[str, Optional[str]] = {
        "python": platform.python_version(),
        "tilelang": version_fn("tilelang"),
        "tvm": version_fn("tvm") or version_fn("apache-tvm"),
        "torch": version_fn("torch"),
        "triton": version_fn("triton"),
        "mlx": version_fn("mlx"),
    }

    tl_mod = import_fn("tilelang")
    tilelang_available = tl_mod is not None
    if tilelang_available and not versions["tilelang"]:
        versions["tilelang"] = getattr(tl_mod, "__version__", "unknown")

    backend = "cpu"
    device_name: Optional[str] = None
    raw_arch: Optional[str] = None
    cuda_version: Optional[str] = None
    hip_version: Optional[str] = None

    torch_mod = import_fn("torch")
    if torch_mod is not None:
        if not versions["torch"]:
            versions["torch"] = getattr(torch_mod, "__version__", None)
        tv = getattr(torch_mod, "version", None)
        cuda_version = getattr(tv, "cuda", None)
        hip_version = getattr(tv, "hip", None)
        cuda_api = getattr(torch_mod, "cuda", None)
        has_gpu = False
        if cuda_api is not None:
            try:
                has_gpu = bool(cuda_api.is_available())
            except Exception:
                has_gpu = False
        if has_gpu:
            backend = "rocm" if hip_version else "cuda"
            try:
                props = cuda_api.get_device_properties(0)
                device_name = getattr(props, "name", None)
                if hip_version:
                    raw_arch = getattr(props, "gcnArchName", None)
                else:
                    major = getattr(props, "major", None)
                    minor = getattr(props, "minor", None)
                    if major is not None and minor is not None:
                        raw_arch = f"sm_{major}{minor}"
            except Exception:
                pass
            if not raw_arch and backend == "cuda":
                try:
                    maj, mino = cuda_api.get_device_capability(0)
                    raw_arch = f"sm_{maj}{mino}"
                except Exception:
                    pass
        elif hip_version:
            backend = "rocm"
        elif cuda_version:
            backend = "cuda"

    if backend == "cpu":
        mlx_mod = import_fn("mlx.core")
        if mlx_mod is not None:
            metal_ok = False
            try:
                metal_api = getattr(mlx_mod, "metal", None)
                metal_ok = bool(metal_api.is_available()) if metal_api is not None else False
            except Exception:
                metal_ok = False
            if metal_ok or (sys.platform == "darwin" and platform.machine() == "arm64"):
                backend = "mlx"
                info: Dict[str, Any] = {}
                try:
                    if hasattr(mlx_mod, "device_info"):
                        info = dict(mlx_mod.device_info())
                    elif hasattr(mlx_mod, "metal") and hasattr(mlx_mod.metal, "device_info"):
                        info = dict(mlx_mod.metal.device_info())
                except Exception:
                    info = {}
                device_name = info.get("device_name") or "Apple Silicon"
                raw_arch = info.get("architecture") or "apple-metal"

    target_arch = classify_target_arch(backend, raw_arch)
    target_supported = target_arch in TARGET_COMPATIBILITY

    return {
        "schema_version": SCHEMA_VERSION,
        "host": {
            "platform": platform.platform(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "backend": backend,
        "device_name": device_name,
        "raw_arch": raw_arch,
        "target_arch": target_arch,
        "target_in_matrix": target_supported,
        "runtime": {
            "cuda": cuda_version,
            "hip": hip_version,
        },
        "versions": versions,
        "tilelang_available": tilelang_available,
        "target_matrix": TARGET_COMPATIBILITY,
        "recommendation": ARCHITECTURE_RECOMMENDATION,
    }


def gemm_tile_config(m: int, backend: str = "cuda") -> Dict[str, int]:
    """Choose TileLang GEMM tile sizes and pipeline stages for shape M and backend."""
    if m <= 16:
        block_m = 16
    elif m <= 64:
        block_m = 64
    else:
        block_m = 128
    block_n = 128
    block_k = 32
    # Multi-stage cp.async pipelining targets CUDA Ampere+; RDNA/Metal use 0 stages safely.
    num_stages = 2 if backend == "cuda" else 0
    threads = 128
    m_padded = ((m + block_m - 1) // block_m) * block_m
    return {
        "block_M": block_m,
        "block_N": block_n,
        "block_K": block_k,
        "num_stages": num_stages,
        "threads": threads,
        "M_padded": m_padded,
    }


def gemm_flops(m: int, n: int, k: int) -> int:
    """Dense GEMM FLOPs: 2 * M * N * K."""
    return 2 * m * n * k


def flash_prefill_flops(batch: int, heads: int, seq_len: int, dim: int, is_causal: bool = True) -> int:
    """Attention prefill FLOPs for QK^T + PV (halved for causal triangular mask)."""
    full = 4 * batch * heads * seq_len * seq_len * dim
    return full // 2 if is_causal else full


def _require_tilelang() -> Tuple[Any, Any]:
    """Import tilelang and tilelang.language or raise a descriptive RuntimeError."""
    try:
        import tilelang  # type: ignore
        import tilelang.language as T  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "tilelang is not installed; install tilelang on a CUDA/ROCm host to compile spike kernels"
        ) from exc
    return tilelang, T


def build_tilelang_gemm_kernel(
    m: int,
    n: int,
    k: int,
    *,
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 32,
    num_stages: int = 2,
    threads: int = 128,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    target: str = "auto",
) -> Any:
    """Build a JIT-compiled TileLang dense fp16 GEMM kernel (A[M,K] @ B[K,N] -> C[M,N])."""
    tilelang, T = _require_tilelang()

    @tilelang.jit(out_idx=[2], target=target)
    def _gemm_factory(
        m_dim: int,
        n_dim: int,
        k_dim: int,
        bm: int,
        bn: int,
        bk: int,
        stages: int,
        n_threads: int,
    ):
        @T.prim_func
        def gemm_main(
            A: T.Tensor((m_dim, k_dim), dtype),
            B: T.Tensor((k_dim, n_dim), dtype),
            C: T.Tensor((m_dim, n_dim), dtype),
        ):
            with T.Kernel(T.ceildiv(n_dim, bn), T.ceildiv(m_dim, bm), threads=n_threads) as (bx, by):
                A_shared = T.alloc_shared((bm, bk), dtype)
                B_shared = T.alloc_shared((bk, bn), dtype)
                C_local = T.alloc_fragment((bm, bn), accum_dtype)
                T.clear(C_local)
                for ko in T.Pipelined(T.ceildiv(k_dim, bk), num_stages=stages):
                    T.copy(A[by * bm, ko * bk], A_shared)
                    T.copy(B[ko * bk, bx * bn], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * bm, bx * bn])

        return gemm_main

    return _gemm_factory(m, n, k, block_m, block_n, block_k, num_stages, threads)


def build_tilelang_flash_prefill_kernel(
    batch: int,
    heads: int,
    seq_len: int,
    dim: int,
    *,
    block_m: int = 64,
    block_n: int = 64,
    num_stages: int = 1,
    threads: int = 128,
    is_causal: bool = True,
    dtype: str = "float16",
    accum_dtype: str = "float32",
    target: str = "auto",
) -> Any:
    """Build a JIT-compiled TileLang causal FlashAttention-2 prefill kernel (B, H, T, D)."""
    tilelang, T = _require_tilelang()
    scale_log2 = (1.0 / math.sqrt(dim)) * 1.44269504

    @tilelang.jit(out_idx=[3], target=target)
    def _flash_factory(
        b_dim: int,
        h_dim: int,
        t_dim: int,
        d_dim: int,
        bm: int,
        bn: int,
        stages: int,
        n_threads: int,
        causal: bool,
    ):
        @T.prim_func
        def flash_main(
            Q: T.Tensor((b_dim, h_dim, t_dim, d_dim), dtype),
            K: T.Tensor((b_dim, h_dim, t_dim, d_dim), dtype),
            V: T.Tensor((b_dim, h_dim, t_dim, d_dim), dtype),
            Output: T.Tensor((b_dim, h_dim, t_dim, d_dim), dtype),
        ):
            with T.Kernel(T.ceildiv(t_dim, bm), h_dim, b_dim, threads=n_threads) as (bx, by, bz):
                Q_shared = T.alloc_shared((bm, d_dim), dtype)
                K_shared = T.alloc_shared((bn, d_dim), dtype)
                V_shared = T.alloc_shared((bn, d_dim), dtype)

                acc_s = T.alloc_fragment((bm, bn), accum_dtype)
                acc_s_cast = T.alloc_fragment((bm, bn), dtype)
                acc_o = T.alloc_fragment((bm, d_dim), accum_dtype)
                scores_max = T.alloc_fragment((bm,), accum_dtype)
                scores_max_prev = T.alloc_fragment((bm,), accum_dtype)
                scores_scale = T.alloc_fragment((bm,), accum_dtype)
                scores_sum = T.alloc_fragment((bm,), accum_dtype)
                logsum = T.alloc_fragment((bm,), accum_dtype)

                T.copy(Q[bz, by, bx * bm : (bx + 1) * bm, :], Q_shared)
                T.fill(acc_o, 0)
                T.fill(logsum, 0)
                T.fill(scores_max, -T.infinity(accum_dtype))

                loop_range = T.ceildiv((bx + 1) * bm, bn) if causal else T.ceildiv(t_dim, bn)
                for k in T.Pipelined(loop_range, num_stages=stages):
                    T.copy(K[bz, by, k * bn : (k + 1) * bn, :], K_shared)
                    T.clear(acc_s)
                    T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if causal:
                        for i, j in T.Parallel(bm, bn):
                            acc_s[i, j] = T.if_then_else(
                                (bx * bm + i >= k * bn + j) and (k * bn + j < t_dim),
                                acc_s[i, j],
                                -T.infinity(accum_dtype),
                            )

                    T.copy(scores_max, scores_max_prev)
                    T.reduce_max(acc_s, scores_max, dim=1, clear=True)
                    for i in T.Parallel(bm):
                        scores_max[i] = T.max(scores_max[i], scores_max_prev[i])
                    for i in T.Parallel(bm):
                        scores_scale[i] = T.exp2(scores_max_prev[i] * scale_log2 - scores_max[i] * scale_log2)
                    for i, j in T.Parallel(bm, d_dim):
                        acc_o[i, j] *= scores_scale[i]
                    for i, j in T.Parallel(bm, bn):
                        acc_s[i, j] = T.exp2(acc_s[i, j] * scale_log2 - scores_max[i] * scale_log2)
                    T.reduce_sum(acc_s, scores_sum, dim=1, clear=True)
                    for i in T.Parallel(bm):
                        logsum[i] = logsum[i] * scores_scale[i] + scores_sum[i]
                    T.copy(acc_s, acc_s_cast)
                    T.copy(V[bz, by, k * bn : (k + 1) * bn, :], V_shared)
                    T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

                for i, j in T.Parallel(bm, d_dim):
                    acc_o[i, j] /= logsum[i]
                T.copy(acc_o, Output[bz, by, bx * bm : (bx + 1) * bm, :])

        return flash_main

    return _flash_factory(batch, heads, seq_len, dim, block_m, block_n, num_stages, threads, is_causal)


def _time_fn(fn: Callable[[], Any], sync_fn: Callable[[], None], warmup: int, iters: int) -> float:
    """Measure median execution time in milliseconds."""
    for _ in range(max(1, warmup)):
        fn()
    sync_fn()
    samples_ms: List[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        fn()
        sync_fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples_ms))


def _benchmark_gemm_live(
    env: Dict[str, Any],
    m_list: Sequence[int],
    k: int,
    n: int,
    warmup: int,
    iters: int,
    baseline_only: bool = False,
) -> List[Dict[str, Any]]:
    """Run dense fp16 GEMM benchmark on CUDA/ROCm (torch) or Apple Silicon (mlx)."""
    backend = env["backend"]
    tl_avail = bool(env["tilelang_available"]) and not baseline_only
    results: List[Dict[str, Any]] = []

    if backend in ("cuda", "rocm"):
        torch = _try_import("torch")
        if torch is None or not torch.cuda.is_available():
            return [
                {
                    "workload": "gemm",
                    "shape": {"M": m, "K": k, "N": n, "dtype": "float16"},
                    "status": "skipped",
                    "reason": "torch GPU runtime unavailable",
                }
                for m in m_list
            ]
        tl_target = "hip" if backend == "rocm" else "cuda"
        sync = torch.cuda.synchronize
        for m in m_list:
            cfg = gemm_tile_config(m, backend=backend)
            a = torch.randn((m, k), device="cuda", dtype=torch.float16)
            b = torch.randn((k, n), device="cuda", dtype=torch.float16)
            ref = torch.matmul(a, b)
            base_ms = _time_fn(lambda: torch.matmul(a, b), sync, warmup, iters)
            flops = gemm_flops(m, n, k)
            row: Dict[str, Any] = {
                "workload": "gemm",
                "shape": {"M": m, "K": k, "N": n, "dtype": "float16"},
                "baseline_impl": "torch.matmul",
                "baseline_ms": round(base_ms, 4),
                "baseline_tflops": round(flops / (base_ms * 1e-3) / 1e12, 3),
                "tile_config": cfg,
            }
            if tl_avail:
                try:
                    m_pad = cfg["M_padded"]
                    t0 = time.perf_counter()
                    kernel = build_tilelang_gemm_kernel(
                        m_pad,
                        n,
                        k,
                        block_m=cfg["block_M"],
                        block_n=cfg["block_N"],
                        block_k=cfg["block_K"],
                        num_stages=cfg["num_stages"],
                        threads=cfg["threads"],
                        target=tl_target,
                    )
                    compile_ms = (time.perf_counter() - t0) * 1000.0
                    a_in = a if m_pad == m else torch.nn.functional.pad(a, (0, 0, 0, m_pad - m))
                    out = kernel(a_in, b)[:m, :]
                    max_abs_err = float((out - ref).abs().max().item())
                    tl_ms = _time_fn(lambda: kernel(a_in, b), sync, warmup, iters)
                    row.update(
                        {
                            "status": "ok",
                            "compile_ms": round(compile_ms, 2),
                            "tilelang_ms": round(tl_ms, 4),
                            "tilelang_tflops": round(flops / (tl_ms * 1e-3) / 1e12, 3),
                            "speedup_vs_baseline": round(base_ms / tl_ms, 4) if tl_ms > 0 else None,
                            "max_abs_err": round(max_abs_err, 6),
                        }
                    )
                except Exception as exc:
                    row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            else:
                row.update({"status": "baseline_only", "reason": "tilelang is not installed"})
            results.append(row)
        return results

    if backend == "mlx":
        mx = _try_import("mlx.core")
        if mx is None:
            return [
                {
                    "workload": "gemm",
                    "shape": {"M": m, "K": k, "N": n, "dtype": "float16"},
                    "status": "skipped",
                    "reason": "mlx unavailable",
                }
                for m in m_list
            ]
        for m in m_list:
            a = mx.random.normal((m, k)).astype(mx.float16)
            b = mx.random.normal((k, n)).astype(mx.float16)
            mx.eval(a, b)

            def _run_mlx():
                c = mx.matmul(a, b)
                mx.eval(c)
                return c

            base_ms = _time_fn(_run_mlx, lambda: None, warmup, iters)
            flops = gemm_flops(m, n, k)
            results.append(
                {
                    "workload": "gemm",
                    "shape": {"M": m, "K": k, "N": n, "dtype": "float16"},
                    "baseline_impl": "mlx.core.matmul",
                    "baseline_ms": round(base_ms, 4),
                    "baseline_tflops": round(flops / (base_ms * 1e-3) / 1e12, 3),
                    "status": "baseline_only",
                    "reason": (
                        "tilelang is not installed"
                        if not env["tilelang_available"]
                        else "tilelang zero-copy MLX launch path unverified"
                    ),
                }
            )
        return results

    return [
        {
            "workload": "gemm",
            "shape": {"M": m, "K": k, "N": n, "dtype": "float16"},
            "status": "skipped",
            "reason": f"unsupported backend for GPU GEMM benchmark: {backend}",
        }
        for m in m_list
    ]


def _benchmark_flash_live(
    env: Dict[str, Any],
    batch: int,
    heads: int,
    seq_len: int,
    dim: int,
    warmup: int,
    iters: int,
    baseline_only: bool = False,
) -> Dict[str, Any]:
    """Run causal fp16 FlashAttention prefill benchmark."""
    backend = env["backend"]
    tl_avail = bool(env["tilelang_available"]) and not baseline_only
    shape = {"B": batch, "H": heads, "T": seq_len, "D": dim, "causal": True, "dtype": "float16"}
    flops = flash_prefill_flops(batch, heads, seq_len, dim, is_causal=True)

    if backend in ("cuda", "rocm"):
        torch = _try_import("torch")
        if torch is None or not torch.cuda.is_available():
            return {"workload": "flash_prefill", "shape": shape, "status": "skipped", "reason": "torch GPU runtime unavailable"}
        tl_target = "hip" if backend == "rocm" else "cuda"
        sync = torch.cuda.synchronize
        q = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16)
        k = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16)
        v = torch.randn((batch, heads, seq_len, dim), device="cuda", dtype=torch.float16)
        sdpa = torch.nn.functional.scaled_dot_product_attention
        ref = sdpa(q, k, v, is_causal=True)
        base_ms = _time_fn(lambda: sdpa(q, k, v, is_causal=True), sync, warmup, iters)
        row: Dict[str, Any] = {
            "workload": "flash_prefill",
            "shape": shape,
            "baseline_impl": "torch.nn.functional.scaled_dot_product_attention",
            "baseline_ms": round(base_ms, 4),
            "baseline_tflops": round(flops / (base_ms * 1e-3) / 1e12, 3),
        }
        if tl_avail:
            try:
                num_stages = 1 if backend == "cuda" else 0
                t0 = time.perf_counter()
                kernel = build_tilelang_flash_prefill_kernel(
                    batch,
                    heads,
                    seq_len,
                    dim,
                    block_m=64,
                    block_n=64,
                    num_stages=num_stages,
                    threads=128,
                    is_causal=True,
                    target=tl_target,
                )
                compile_ms = (time.perf_counter() - t0) * 1000.0
                out = kernel(q, k, v)
                max_abs_err = float((out - ref).abs().max().item())
                tl_ms = _time_fn(lambda: kernel(q, k, v), sync, warmup, iters)
                row.update(
                    {
                        "status": "ok",
                        "compile_ms": round(compile_ms, 2),
                        "tilelang_ms": round(tl_ms, 4),
                        "tilelang_tflops": round(flops / (tl_ms * 1e-3) / 1e12, 3),
                        "speedup_vs_baseline": round(base_ms / tl_ms, 4) if tl_ms > 0 else None,
                        "max_abs_err": round(max_abs_err, 6),
                    }
                )
            except Exception as exc:
                row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        else:
            row.update({"status": "baseline_only", "reason": "tilelang is not installed"})
        return row

    if backend == "mlx":
        mx = _try_import("mlx.core")
        if mx is None:
            return {"workload": "flash_prefill", "shape": shape, "status": "skipped", "reason": "mlx unavailable"}
        scale = 1.0 / math.sqrt(dim)
        q = mx.random.normal((batch, heads, seq_len, dim)).astype(mx.float16)
        k = mx.random.normal((batch, heads, seq_len, dim)).astype(mx.float16)
        v = mx.random.normal((batch, heads, seq_len, dim)).astype(mx.float16)
        mx.eval(q, k, v)

        def _run_mlx_sdpa():
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
            mx.eval(out)
            return out

        base_ms = _time_fn(_run_mlx_sdpa, lambda: None, warmup, iters)
        return {
            "workload": "flash_prefill",
            "shape": shape,
            "baseline_impl": "mlx.core.fast.scaled_dot_product_attention",
            "baseline_ms": round(base_ms, 4),
            "baseline_tflops": round(flops / (base_ms * 1e-3) / 1e12, 3),
            "status": "baseline_only",
            "reason": (
                "tilelang is not installed"
                if not env["tilelang_available"]
                else "tilelang Metal FlashAttention unverified on MLX"
            ),
        }

    return {
        "workload": "flash_prefill",
        "shape": shape,
        "status": "skipped",
        "reason": f"unsupported backend for GPU flash prefill benchmark: {backend}",
    }


def run_benchmarks(
    mode: str,
    env: Dict[str, Any],
    *,
    m_list: Sequence[int] = DEFAULT_GEMM_M,
    k: int = DEFAULT_GEMM_K,
    n: int = DEFAULT_GEMM_N,
    flash_b: int = DEFAULT_FLASH_B,
    flash_h: int = DEFAULT_FLASH_H,
    flash_t: int = DEFAULT_FLASH_T,
    flash_d: int = DEFAULT_FLASH_D,
    warmup: int = 5,
    iters: int = 20,
    baseline_only: bool = False,
) -> Dict[str, Any]:
    """Run requested benchmarks or return structured skipped records when tilelang is absent."""
    want_gemm = mode in ("gemm", "all")
    want_flash = mode in ("flash", "all")
    tl_avail = bool(env["tilelang_available"])

    if not tl_avail and not baseline_only:
        skipped: Dict[str, Any] = {
            "mode": mode,
            "status": "skipped",
            "reason": "tilelang is not installed",
            "tilelang_available": False,
        }
        if want_gemm:
            skipped["gemm"] = [
                {
                    "workload": "gemm",
                    "shape": {"M": m, "K": k, "N": n, "dtype": "float16"},
                    "tile_config": gemm_tile_config(m, backend=env["backend"]),
                    "status": "skipped",
                    "reason": "tilelang is not installed",
                }
                for m in m_list
            ]
        if want_flash:
            skipped["flash_prefill"] = {
                "workload": "flash_prefill",
                "shape": {
                    "B": flash_b,
                    "H": flash_h,
                    "T": flash_t,
                    "D": flash_d,
                    "causal": True,
                    "dtype": "float16",
                },
                "status": "skipped",
                "reason": "tilelang is not installed",
            }
        return skipped

    out: Dict[str, Any] = {
        "mode": mode,
        "status": "ok" if tl_avail else "baseline_only",
        "tilelang_available": tl_avail,
    }
    if want_gemm:
        out["gemm"] = _benchmark_gemm_live(
            env, m_list, k, n, warmup=warmup, iters=iters, baseline_only=baseline_only
        )
    if want_flash:
        out["flash_prefill"] = _benchmark_flash_live(
            env,
            flash_b,
            flash_h,
            flash_t,
            flash_d,
            warmup=warmup,
            iters=iters,
            baseline_only=baseline_only,
        )
    return out


def format_report_text(report: Dict[str, Any]) -> str:
    """Format probe and benchmark report as concise human-readable text."""
    env = report["environment"]
    v = env["versions"]
    lines = [
        "=== Kyojin TileLang Feasibility Spike ===",
        f"Host:        {env['host']['platform']} ({env['host']['machine']})",
        f"Backend:     {env['backend']} (device={env['device_name'] or 'n/a'}, target={env['target_arch'] or 'n/a'})",
        f"TileLang:    {'AVAILABLE (' + str(v['tilelang']) + ')' if env['tilelang_available'] else 'NOT INSTALLED'}",
        (
            "Versions:    "
            f"python={v['python']} torch={v['torch'] or '-'} triton={v['triton'] or '-'} "
            f"mlx={v['mlx'] or '-'} tvm={v['tvm'] or '-'}"
        ),
        "",
        "Target Matrix:",
    ]
    for arch, meta in env["target_matrix"].items():
        marker = "*" if arch == env["target_arch"] else " "
        lines.append(
            f" {marker} {arch:11s} [{meta['backend']:4s}] maturity={meta['maturity']:12s} "
            f"gemm={meta['dense_fp16_gemm']} | flash={meta['flash_prefill_fp16']}"
        )
    rec = env["recommendation"]
    lines.append("")
    lines.append(f"Decision:    {rec['v2_decision']} — {rec['v2_summary']}")

    bench = report.get("benchmarks")
    if bench is not None:
        lines.append("")
        lines.append(f"Benchmarks (mode={bench['mode']}, status={bench['status']}):")
        if bench.get("reason"):
            lines.append(f"  Reason: {bench['reason']}")
        for row in bench.get("gemm", []):
            sh = row["shape"]
            if row["status"] == "ok":
                lines.append(
                    f"  GEMM M={sh['M']:4d} K={sh['K']} N={sh['N']}: "
                    f"tilelang={row['tilelang_ms']:.3f}ms ({row['tilelang_tflops']:.1f} TF) "
                    f"vs {row['baseline_impl']}={row['baseline_ms']:.3f}ms ({row['baseline_tflops']:.1f} TF) "
                    f"x{row['speedup_vs_baseline']:.2f} compile={row['compile_ms']:.0f}ms err={row['max_abs_err']:.2e}"
                )
            elif row["status"] == "baseline_only":
                lines.append(
                    f"  GEMM M={sh['M']:4d} K={sh['K']} N={sh['N']}: "
                    f"{row['baseline_impl']}={row['baseline_ms']:.3f}ms ({row['baseline_tflops']:.1f} TF) "
                    f"[{row['reason']}]"
                )
            else:
                lines.append(
                    f"  GEMM M={sh['M']:4d} K={sh['K']} N={sh['N']}: {row['status']} ({row.get('reason') or row.get('error')})"
                )
        fl = bench.get("flash_prefill")
        if fl is not None:
            sh = fl["shape"]
            tag = f"B={sh['B']} H={sh['H']} T={sh['T']} D={sh['D']} causal"
            if fl["status"] == "ok":
                lines.append(
                    f"  FLASH {tag}: "
                    f"tilelang={fl['tilelang_ms']:.3f}ms ({fl['tilelang_tflops']:.1f} TF) "
                    f"vs {fl['baseline_impl']}={fl['baseline_ms']:.3f}ms ({fl['baseline_tflops']:.1f} TF) "
                    f"x{fl['speedup_vs_baseline']:.2f} compile={fl['compile_ms']:.0f}ms err={fl['max_abs_err']:.2e}"
                )
            elif fl["status"] == "baseline_only":
                lines.append(
                    f"  FLASH {tag}: {fl['baseline_impl']}={fl['baseline_ms']:.3f}ms ({fl['baseline_tflops']:.1f} TF) [{fl['reason']}]"
                )
            else:
                lines.append(f"  FLASH {tag}: {fl['status']} ({fl.get('reason') or fl.get('error')})")

    return "\n".join(lines)


def _parse_int_csv(raw: str) -> List[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise argparse.ArgumentTypeError("expected comma-separated positive integers")
    return vals


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Kyojin TileLang feasibility spike (probe + dense fp16 GEMM / causal flash prefill)."
    )
    p.add_argument("--check", action="store_true", help="Inspect host backend, versions, and target matrix.")
    p.add_argument(
        "--bench",
        choices=("gemm", "flash", "all"),
        default=None,
        help="Run TileLang vs baseline benchmarks (gracefully skips with exit 0 if tilelang is absent).",
    )
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON to stdout.")
    p.add_argument(
        "--baseline-only",
        action="store_true",
        help="Run native torch/mlx baseline timing even when tilelang is not installed.",
    )
    p.add_argument("--gemm-m", type=_parse_int_csv, default=list(DEFAULT_GEMM_M), help="Comma-separated GEMM M sizes.")
    p.add_argument("--gemm-k", type=int, default=DEFAULT_GEMM_K, help="GEMM K dimension.")
    p.add_argument("--gemm-n", type=int, default=DEFAULT_GEMM_N, help="GEMM N dimension.")
    p.add_argument("--flash-b", type=int, default=DEFAULT_FLASH_B, help="Flash prefill batch size.")
    p.add_argument("--flash-h", type=int, default=DEFAULT_FLASH_H, help="Flash prefill num heads.")
    p.add_argument("--flash-t", type=int, default=DEFAULT_FLASH_T, help="Flash prefill sequence length.")
    p.add_argument("--flash-d", type=int, default=DEFAULT_FLASH_D, help="Flash prefill head dim.")
    p.add_argument("--warmup", type=int, default=5, help="Benchmark warmup iterations.")
    p.add_argument("--iters", type=int, default=20, help="Benchmark timed iterations.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    do_check = args.check or (args.bench is None)
    env = probe_environment()
    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "mode": "check+bench" if (do_check and args.bench) else ("bench" if args.bench else "check"),
        "environment": env,
    }
    if args.bench is not None:
        report["benchmarks"] = run_benchmarks(
            args.bench,
            env,
            m_list=args.gemm_m,
            k=args.gemm_k,
            n=args.gemm_n,
            flash_b=args.flash_b,
            flash_h=args.flash_h,
            flash_t=args.flash_t,
            flash_d=args.flash_d,
            warmup=args.warmup,
            iters=args.iters,
            baseline_only=args.baseline_only,
        )

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
