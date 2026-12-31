"""Memory-bandwidth roofline: one tool for mlx (Apple GPU), torch-cuda and torch-rocm. Prints ONE JSON line per run.

Three kernels over a buffer of --gib GiB (default 4, the minimum: smaller buffers measure caches, not DRAM):
  read   sum of the buffer (bytes = buffer)                    - the decode ceiling (weights are read, not written). On MLX a float4
         metal_kernel read-reduce (grid-stride, 4 independent float4 accumulators x 4 loads in flight, simd_sum, one partial per simdgroup,
         then a tiny mx.sum; --read-threads / --read-tg); mx.sum itself is reported as `read_mx_sum`. On one M5 Ultra: mx.sum 928-1005 GB/s
         (spread up to 22 %), a single-accumulator v2 kernel 346 (latency-bound), copy 1072
  copy   dst <- src (bytes = 2 x buffer: read + write)
  write  dst <- constant (bytes = buffer)
Each kernel: warm-up >= --warmup-s seconds (clocks up, allocator caches primed), then >= --iters timed iterations (one device sync each).
Reports per kernel: GB/s min / median / max (GB = 1e9 bytes), ms median, % of the vendor peak (table below, sources in comments) and a spread
flag; every kernel's result is checked (an elided op cannot report a bandwidth). `write_suspect`: the fill reached < 50 % of the copy's GB/s, a
weak fill kernel rather than the hardware. `read_suspect`: the read kernel reached < 90 % of the copy's GB/s, a kernel limit.
`ceiling_gbps` / `ceiling_kernel`: the best median of read, read_mx_sum and copy (a read slower than the copy cannot be the ceiling).

Why the kernels are written this way:
  - mlx is lazy and `mx.full` is a broadcast (no bytes written): write and copy use two tiny Metal kernels (float4 per thread) whose outputs are
    real buffers; the allocator cache limit is raised so every timed output reuses a warm buffer (a fresh 4 GiB allocation per iteration pays
    page mapping: the same `buf + 0` gave 1007 and 483 GB/s on one Mac).
  - torch: in-place ops on preallocated, first-touched buffers (copy_, fill_), sum for the read.

Usage: python tools/roofline.py [--backend auto|mlx|torch] [--gib 4] [--iters 20] [--warmup-s 2] [--peak GBPS] [--out FILE]
       python tools/roofline.py --dry-run [--backend mlx|torch]   (CPU, 64 MiB, no minimums: checks the tool, measures nothing useful)
Lane owners run it on their GPU (about 30 s per machine); the JSON line is the bandwidth reference for "% of ceiling" claims."""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

VERSION = 3

# Vendor peak DRAM bandwidth, GB/s (1e9 B/s). (match, peak, source). Matched case-insensitively against the device name / arch; the first
# match wins (longer names first). Apple binned chips: (name, gpu_cores) entries take precedence over the plain name.
#   Apple: apple.com "tech specs" pages and Apple Newsroom launch posts (M1 .. M4 families); M3 Ultra 819 GB/s: Mac Studio (2025) tech specs.
#   Apple M5: Apple Newsroom, Oct 2025 (153 GB/s). M5 Ultra 1200: PRIMARY, https://support.apple.com/en-us/128107 (Mac Studio 2026 tech specs:
#   M5 Ultra 30-core CPU / 64-core GPU, 1.2 TB/s; checked on a Mac17,15). M5 Max 614: Mac Studio (2026) tech specs as quoted by press and spec
#   aggregators (cpu-monkey, memorybandwidth.dev) - SECONDARY, re-check against apple.com.
#   AMD Strix Halo (Ryzen AI Max 385 / 390 / 395, Radeon 8050S / 8060S, gfx1151): LPDDR5X-8000 x 256 bit = 256 GB/s, derived from AMD's
#   memory spec (amd.com product pages list type and speed, not a bandwidth figure).
#   NVIDIA: nvidia.com product spec pages (GeForce RTX 30 / 40 / 50 series, A100 / H100 / L40S datasheets).
#   AMD discrete: amd.com product spec pages (Radeon RX 7900 XTX, Instinct MI300X).
APPLE_BINNED = {("apple m3 max", 30): 300.0, ("apple m3 max", 40): 400.0, ("apple m4 max", 32): 410.0, ("apple m4 max", 40): 546.0}
PEAKS = [
    ("apple m5 ultra", 1200.0, "primary: https://support.apple.com/en-us/128107 (Mac Studio 2026, M5 Ultra 30-core CPU / 64-core GPU, 1.2 TB/s)"),
    ("apple m5 max", 614.0, "Mac Studio 2026 tech specs (secondary sources)"),
    ("apple m5", 153.0, "Apple Newsroom Oct 2025"),
    ("apple m4 max", 546.0, "apple.com M4 Max (40-core GPU); 32-core 410"),
    ("apple m4 pro", 273.0, "apple.com M4 Pro"),
    ("apple m4", 120.0, "apple.com M4"),
    ("apple m3 ultra", 819.0, "Mac Studio 2025 tech specs"),
    ("apple m3 max", 400.0, "apple.com M3 Max (40-core GPU); 30-core 300"),
    ("apple m3 pro", 150.0, "apple.com M3 Pro"),
    ("apple m3", 100.0, "apple.com M3"),
    ("apple m2 ultra", 800.0, "apple.com M2 Ultra"),
    ("apple m2 max", 400.0, "apple.com M2 Max"),
    ("apple m2 pro", 200.0, "apple.com M2 Pro"),
    ("apple m2", 100.0, "apple.com M2"),
    ("apple m1 ultra", 800.0, "apple.com M1 Ultra"),
    ("apple m1 max", 400.0, "apple.com M1 Max"),
    ("apple m1 pro", 200.0, "apple.com M1 Pro"),
    ("apple m1", 68.25, "apple.com M1"),
    ("gfx1151", 256.0, "Strix Halo: LPDDR5X-8000 x 256-bit (derived from amd.com memory spec)"),
    ("8060s", 256.0, "Strix Halo: LPDDR5X-8000 x 256-bit (derived from amd.com memory spec)"),
    ("8050s", 256.0, "Strix Halo: LPDDR5X-8000 x 256-bit (derived from amd.com memory spec)"),
    ("mi300x", 5300.0, "amd.com Instinct MI300X"),
    ("7900 xtx", 960.0, "amd.com Radeon RX 7900 XTX"),
    ("h100 pcie", 2000.0, "nvidia.com H100 PCIe"),
    ("h100", 3350.0, "nvidia.com H100 SXM"),
    ("a100-sxm4-80gb", 2039.0, "nvidia.com A100 80GB SXM"),
    ("a100 80gb", 1935.0, "nvidia.com A100 80GB PCIe"),
    ("a100", 1555.0, "nvidia.com A100 40GB"),
    ("l40s", 864.0, "nvidia.com L40S"),
    ("rtx 6000 ada", 960.0, "nvidia.com RTX 6000 Ada"),
    ("rtx 5090", 1792.0, "nvidia.com GeForce RTX 5090"),
    ("rtx 4090", 1008.0, "nvidia.com GeForce RTX 4090"),
    ("rtx 4080", 716.8, "nvidia.com GeForce RTX 4080"),
    ("rtx 4070", 504.0, "nvidia.com GeForce RTX 4070"),
    ("rtx 4060", 272.0, "nvidia.com GeForce RTX 4060"),
    ("rtx 3090 ti", 1008.0, "nvidia.com GeForce RTX 3090 Ti"),
    ("rtx 3090", 936.0, "nvidia.com GeForce RTX 3090"),
    ("rtx 3080", 760.0, "nvidia.com GeForce RTX 3080 10GB"),
    ("rtx 3070", 448.0, "nvidia.com GeForce RTX 3070"),
    ("rtx 3060", 360.0, "nvidia.com GeForce RTX 3060 12GB"),
]


def vendor_peak(name: str, arch: str = "", gpu_cores=None):
    """(peak GB/s, source) or (None, None) for an unknown device"""
    keys = [k.lower() for k in (name or "", arch or "") if k]

    def has(lk, m):                                             # whole-word match ("rtx 3090" also matches "rtx 3090 ti": PEAKS order decides)
        return re.search(r"(^|[^a-z0-9])" + re.escape(m) + r"($|[^a-z0-9])", lk) is not None

    for lk in keys:
        for (bn, cores), pk in APPLE_BINNED.items():
            if gpu_cores and int(gpu_cores) == cores and has(lk, bn):
                return pk, f"apple.com {bn} ({cores}-core GPU)"
    for lk in keys:
        for m, pk, src in PEAKS:                                # longer names first in PEAKS: "apple m4 max" is tried before "apple m4"
            if has(lk, m):
                return pk, src
    return None, None


MACHINE_PEAK_GBPS = {"mac": 1200.0, "rtx": 936.0, "strix": 256.0, "strix1": 256.0, "strix2": 256.0}


def spec_ceiling(plain_bw_tps: float | None, tau: float | None) -> float | None:
    """Effective speculative decode ceiling = 1-round BW ceiling * measured mean accepted tokens/round (tau)."""
    if plain_bw_tps is None or tau is None or plain_bw_tps <= 0 or tau <= 0:
        return None
    return float(plain_bw_tps) * float(tau)


def kv_compression_factor(kv_format: str | None, head_dim: int = 128) -> float:
    """Ratio of compressed/quantized KV bytes per token relative to fp16 (1.0 = fp16, <1.0 = compressed)."""
    if not kv_format:
        return 1.0
    s = str(kv_format).strip().lower()
    if s in ("", "fp16", "bf16", "f16", "16", "none", "off"):
        return 1.0
    if "fp8" in s or "e4m3" in s or "e5m2" in s:
        return 0.5
    m = re.search(r"\bk(\d+)v(\d+)\b", s)
    if m:
        kb, vb = int(m.group(1)), int(m.group(2))
        if "tq" in s:
            return (kb + vb + 32.0 / max(int(head_dim), 32)) / 32.0
        return (kb + vb + 1.0) / 32.0  # packed 32-ch group fp16 scales (k + v)
    m = re.match(r"^(\d+):(\d+)(?::\d+:\d+)?$", s)
    if m:
        kb, vb = int(m.group(1)), int(m.group(2))
        return (kb + vb + 32.0 / max(int(head_dim), 32)) / 32.0
    return 1.0


def decode_bw_ceiling(bw_gbps: float, active_weight_gb: float, ctx_tokens: int = 0, kv_bytes_per_tok_fp16: float = 0.0,
                      *, kv_format: str | None = None, kv_bytes_per_tok: float | None = None, head_dim: int = 128,
                      sparse_ratio: float = 1.0, tau: float = 1.0) -> float | None:
    """Physical decode BW ceiling (tok/s) accounting for active weights, real KV bytes/token (compressed/sparse/pooled), and tau."""
    if bw_gbps <= 0 or active_weight_gb < 0 or tau <= 0:
        return None
    if kv_bytes_per_tok is not None:
        kv_b = float(ctx_tokens) * float(kv_bytes_per_tok) * max(0.0, float(sparse_ratio))
    else:
        kv_b = float(ctx_tokens) * float(kv_bytes_per_tok_fp16) * kv_compression_factor(kv_format, head_dim) * max(0.0, float(sparse_ratio))
    total_b = float(active_weight_gb) * 1e9 + kv_b
    if total_b <= 0:
        return None
    return (float(bw_gbps) * 1e9 / total_b) * float(tau)


def adjust_long_ctx_ceiling(fp16_ceil_tps: float, bw_gbps: float, weight_gb: float | None, ctx_tokens: int,
                            *, kv_format: str | None = None, kv_bytes_per_tok: float | None = None,
                            head_dim: int = 128, sparse_ratio: float = 1.0) -> float:
    """Adjust an fp16-assumed long-ctx BW ceiling when compressed/TQ/sparse KV is active."""
    if fp16_ceil_tps <= 0 or bw_gbps <= 0 or ctx_tokens <= 0:
        return fp16_ceil_tps
    factor = kv_compression_factor(kv_format, head_dim) * max(0.0, float(sparse_ratio))
    if kv_bytes_per_tok is not None and weight_gb is not None and weight_gb > 0:
        adj = decode_bw_ceiling(bw_gbps, weight_gb, ctx_tokens, kv_bytes_per_tok=kv_bytes_per_tok, sparse_ratio=sparse_ratio)
        return adj if adj is not None else fp16_ceil_tps
    if factor >= 0.999 or weight_gb is None or weight_gb <= 0:
        return fp16_ceil_tps
    total_fp16_b = (bw_gbps * 1e9) / fp16_ceil_tps
    wt_b = weight_gb * 1e9
    if total_fp16_b <= wt_b:
        return fp16_ceil_tps
    kv_fp16_b = total_fp16_b - wt_b
    return (bw_gbps * 1e9) / (wt_b + kv_fp16_b * factor)


def _apple_info():
    name, cores = None, None
    try:
        name = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip() or None
        out = subprocess.run(["ioreg", "-l"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        cores = int(m.group(1)) if m else None
    except Exception:
        pass
    return name, cores


def stats(times, nbytes, peak):
    gbps = sorted(nbytes / t / 1e9 for t in times)
    med = statistics.median(gbps)
    r = {"gbps_min": round(gbps[0], 2), "gbps_median": round(med, 2), "gbps_max": round(gbps[-1], 2),
         "ms_median": round(statistics.median(times) * 1e3, 3), "iters": len(times), "bytes": int(nbytes),
         "spread": round((gbps[-1] - gbps[0]) / med, 4) if med else None}
    r["unstable"] = bool(r["spread"] is not None and r["spread"] > 0.10)
    if peak:
        r["pct_peak_median"] = round(100.0 * med / peak, 1)
        r["pct_peak_max"] = round(100.0 * gbps[-1] / peak, 1)
    return r


def bench(fn, sync, warmup_s, iters):
    t_end = time.perf_counter() + warmup_s
    nw = 0
    while nw < 2 or time.perf_counter() < t_end:
        fn()
        sync()
        nw += 1
    ts = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return ts, nw


# ------------------------------------------------------------------ torch (cuda / rocm / cpu dry run)
def run_torch(a, n):
    import torch
    dev = "cpu" if a.dry_run else "cuda"
    if dev == "cuda" and not torch.cuda.is_available():
        raise SystemExit("roofline: torch sees no GPU (use --dry-run for a CPU check)")
    src = torch.empty(n, dtype=torch.float32, device=dev)
    dst = torch.empty_like(src)
    src.fill_(1.0)
    dst.fill_(0.0)                                                # first touch of both buffers before any timing
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    sync()
    box = {}
    hip = bool(getattr(torch.version, "hip", None))
    if dev == "cuda":
        p = torch.cuda.get_device_properties(0)
        name, arch = p.name, (getattr(p, "gcnArchName", "") or "").split(":")[0]
        backend = "torch-rocm" if hip else "torch-cuda"
    else:
        name, arch, backend = platform.processor() or platform.machine(), "", "torch-cpu"
    kern = {"read": (lambda: box.__setitem__("s", src.sum()), n * 4),
            "copy": (lambda: dst.copy_(src), 2 * n * 4),
            "write": (lambda: dst.fill_(2.0), n * 4)}

    def check(k):
        if k == "read":
            return float(box["s"]) == float(n)
        if k == "copy":
            return bool((dst[:: max(1, n // 4096)] == 1.0).all())
        return bool((dst[:: max(1, n // 4096)] == 2.0).all())
    meta = {"backend": backend, "device_name": name, "arch": arch, "gpu_cores": None, "torch": torch.__version__,
            "methods": {"read": "torch.sum", "copy": "Tensor.copy_ (preallocated)", "write": "Tensor.fill_ (preallocated)"}}
    return kern, sync, check, meta


# ------------------------------------------------------------------ mlx (apple gpu / cpu dry run)
_COPY = """
    uint i = thread_position_in_grid.x;
    ((device float4*)out)[i] = ((const device float4*)src)[i];
"""
_READ = """
    // grid-stride float4 read: 4 independent accumulators, 4 loads in flight per iteration (coalesced, one grid stride apart),
    // then simd_sum and one partial per simdgroup (threadgroup size: a multiple of the simd width)
    const device float4* s4 = (const device float4*)src;
    const ulong n4 = (ulong)nv[0];
    const ulong st = (ulong)threads_per_grid.x;
    ulong i = (ulong)thread_position_in_grid.x;
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (; i + 3 * st < n4; i += 4 * st) {
        a0 += s4[i];
        a1 += s4[i + st];
        a2 += s4[i + 2 * st];
        a3 += s4[i + 3 * st];
    }
    for (; i < n4; i += st) {
        a0 += s4[i];
    }
    const float4 acc = (a0 + a1) + (a2 + a3);
    float t = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
    if (thread_index_in_simdgroup == 0) {
        out[thread_position_in_grid.x / threads_per_simdgroup] = t;
    }
"""
READ_THREADS = 1 << 22                                          # 4 Mi threads: 64 float4 per thread at 4 GiB (16 unrolled iterations), 128 Ki partials
READ_TG = 1024                                                  # threadgroup of the read kernel; falls back to 256 when the pipeline refuses it
_WRITE = """
    uint i = thread_position_in_grid.x;
    ((device float4*)out)[i] = float4(v[0]);
"""


def run_mlx(a, n):
    import mlx.core as mx
    if a.dry_run:
        mx.set_default_device(mx.cpu)
    nbytes = n * 4
    try:
        mx.set_cache_limit(max(4 * nbytes, 1 << 30))            # timed outputs reuse a warm cached buffer (no page mapping per iteration)
    except Exception:
        pass
    src = mx.ones((n,), dtype=mx.float32)
    mx.eval(src)
    box = {}
    gpu = not a.dry_run and mx.metal.is_available()
    if gpu:
        kc = mx.fast.metal_kernel(name="roofline_copy", input_names=["src"], output_names=["out"], source=_COPY)
        kw = mx.fast.metal_kernel(name="roofline_write", input_names=["v"], output_names=["out"], source=_WRITE)
        kr = mx.fast.metal_kernel(name="roofline_read", input_names=["src", "nv"], output_names=["out"], source=_READ)
        val = mx.array([2.0], dtype=mx.float32)
        nv = mx.array([n // 4], dtype=mx.uint64)
        mx.eval(val, nv)
        rt = {"tg": int(getattr(a, "read_tg", READ_TG) or READ_TG)}

        def _thr():
            t = int(getattr(a, "read_threads", READ_THREADS) or READ_THREADS)
            return max(rt["tg"], min(t, n // 4) // rt["tg"] * rt["tg"])

        def read():
            thr = _thr()
            part = kr(inputs=[src, nv], grid=(thr, 1, 1), threadgroup=(rt["tg"], 1, 1), output_shapes=[(thr // 32,)], output_dtypes=[mx.float32])[0]
            box["s"] = mx.sum(part)
            mx.eval(box["s"])

        try:
            read()
        except Exception as e:                                  # noqa: BLE001  the pipeline's max threads per threadgroup is below the ask
            if rt["tg"] == 256:
                raise
            rt["fallback"] = f"threadgroup {rt['tg']} refused ({type(e).__name__}), 256 used"
            rt["tg"] = 256
            read()

        def copy():
            box["o"] = kc(inputs=[src], grid=(n // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0]
            mx.eval(box["o"])

        def write():
            box["o"] = kw(inputs=[val], grid=(n // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n,)], output_dtypes=[mx.float32])[0]
            mx.eval(box["o"])
        methods = {"read": f"metal_kernel float4 read-reduce, 4 accumulators x 4 loads ({_thr()} threads, threadgroup {rt['tg']}, simd_sum partials)"
                           f" + mx.sum of partials" + (f"; {rt['fallback']}" if "fallback" in rt else ""),
                   "read_mx_sum": "mx.sum", "copy": "metal_kernel float4 copy", "write": "metal_kernel float4 fill"}
    else:
        def read():
            box["s"] = mx.sum(src)
            mx.eval(box["s"])
        def copy():
            box["o"] = src + 0
            mx.eval(box["o"])

        def write():
            box["o"] = mx.contiguous(mx.full((n,), 2.0, dtype=mx.float32))
            mx.eval(box["o"])
        methods = {"read": "mx.sum (cpu dry run)", "read_mx_sum": "mx.sum", "copy": "src + 0 (cpu dry run)",
                   "write": "mx.contiguous(mx.full) (cpu dry run)"}

    def read_mx_sum():
        box["s2"] = mx.sum(src)
        mx.eval(box["s2"])

    def sync():
        mx.synchronize()

    def check(k):
        if k in ("read", "read_mx_sum"):
            v = float(box["s" if k == "read" else "s2"].item())
            return abs(v - float(n)) <= 1e-6 * n
        o = box["o"]
        step = max(1, n // 4096)
        want = 1.0 if k == "copy" else 2.0
        return bool(mx.all(o[::step] == want).item())
    name, cores = (_apple_info() if platform.system() == "Darwin" else (None, None))
    try:
        di = mx.device_info()
        name = name or di.get("device_name")
    except Exception:
        pass
    meta = {"backend": "mlx-cpu" if a.dry_run else "mlx", "device_name": name, "arch": "", "gpu_cores": cores,
            "mlx": getattr(mx, "__version__", None), "methods": methods}
    return {"read": (read, nbytes), "read_mx_sum": (read_mx_sum, nbytes), "copy": (copy, 2 * nbytes), "write": (write, nbytes)}, sync, check, meta


def pick_backend(b):
    if b != "auto":
        return b
    try:
        import mlx.core as mx  # noqa: F401
        if platform.system() == "Darwin":
            return "mlx"
    except Exception:
        pass
    return "torch"


def ceiling(res: dict) -> dict:
    """the working ceiling: the best median of read, read_mx_sum and copy (r + w counted). A read kernel below the copy is a kernel limit
    (read_suspect), not the hardware, so the copy then stands in for the read ceiling"""
    c = {k: res[k]["gbps_median"] for k in ("read", "read_mx_sum", "copy") if k in res and res[k].get("gbps_median") is not None}
    if not c:
        return {"ceiling_gbps": None, "ceiling_kernel": None}
    k = max(c, key=lambda x: c[x])
    return {"ceiling_gbps": c[k], "ceiling_kernel": k}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default="auto", choices=("auto", "mlx", "torch"))
    ap.add_argument("--gib", type=float, default=4.0)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup-s", type=float, default=2.0)
    ap.add_argument("--kernels", default="read,read_mx_sum,copy,write", help="read_mx_sum: MLX only (ignored on torch)")
    ap.add_argument("--peak", type=float, default=None, help="override the vendor peak, GB/s")
    ap.add_argument("--read-threads", type=int, default=READ_THREADS, help="MLX read kernel: grid threads (default 2^22)")
    ap.add_argument("--read-tg", type=int, default=READ_TG, help="MLX read kernel: threadgroup size, a multiple of 32 (default 1024, 256 on refusal)")
    ap.add_argument("--dry-run", action="store_true", help="CPU, 64 MiB, short warm-up: checks the tool only")
    ap.add_argument("--out", default=None, help="also append the JSON line to this file")
    a = ap.parse_args(argv)
    if a.dry_run:
        a.gib, a.iters, a.warmup_s = min(a.gib, 1.0 / 16), min(a.iters, 3), min(a.warmup_s, 0.05)
    elif a.gib < 4 or a.iters < 20 or a.warmup_s < 2:
        ap.error("a reference run needs --gib >= 4, --iters >= 20 and --warmup-s >= 2 (use --dry-run for a quick check)")
    n = int(a.gib * (1 << 30)) // 16 * 4                          # float32 elements, a multiple of 4 (float4 kernels)
    backend = pick_backend(a.backend)
    kern, sync, check, meta = (run_mlx if backend == "mlx" else run_torch)(a, n)
    peak, src = (a.peak, "--peak") if a.peak else vendor_peak(meta["device_name"] or "", meta["arch"], meta["gpu_cores"])
    if a.dry_run:
        peak, src = None, "dry run: no peak"
    res = {}
    for k in [x.strip() for x in a.kernels.split(",") if x.strip()]:
        if k not in kern:
            continue
        fn, nb = kern[k]
        ts, nw = bench(fn, sync, a.warmup_s, a.iters)
        r = stats(ts, nb, peak)
        r["warmup_iters"] = nw
        r["check_ok"] = check(k)
        res[k] = r
    line = {"tool": "roofline", "version": VERSION, "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "host": platform.node(), "os": f"{platform.system()} {platform.release()}", "python": sys.version.split()[0], **meta,
            "dtype": "float32", "buffer_bytes": n * 4, "warmup_s": a.warmup_s, "iters": a.iters, "peak_gbps": peak, "peak_source": src,
            "dry_run": bool(a.dry_run), "kernels": res,
            **ceiling(res),
            "write_suspect": bool("write" in res and "copy" in res and res["write"]["gbps_median"] < 0.5 * res["copy"]["gbps_median"]),
            "read_suspect": bool("read" in res and "copy" in res and res["read"]["gbps_median"] < 0.9 * res["copy"]["gbps_median"]),
            "ok": all(r["check_ok"] for r in res.values())}
    s = json.dumps(line, sort_keys=False)
    print(s, flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(s + "\n")
    return 0 if line["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
