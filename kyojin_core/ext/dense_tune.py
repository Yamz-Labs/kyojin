"""Pre-tune the dense prefill GEMM shapes before serving (ROCm exl3 weights).

The in-tree hgemm tuner (csrc/hgemm.cu, EXL3_DENSE_GEMM_TUNE) screens every rocBLAS solution (~2.6 s per shape). A request that meets
an untuned key runs the default GEMM and queues the key (hgemm_tune_pending: tuned while the server is idle, server/gemm_idle);
EXL3_DENSE_GEMM_TUNE_INLINE=1 = the former tuning inside the request (a new tail length or a bigger chunk cost one 40-100 s stall).
The cache file already lists every (n, k) shape earlier runs met; cross those with every row class up to the prefill chunk and
pay the tuning here, once per rocBLAS build (a cached key costs nothing). Tuned winners are bit-exact with the default path.
Returns (keys, seconds). Never raises: any failure leaves the lazy in-request tuning as it was.
"""
from __future__ import annotations

import os
import time
from pathlib import Path


def tune_path() -> Path:
    p = os.environ.get("EXL3_DENSE_GEMM_TUNE_FILE")
    return Path(p) if p else Path(os.environ.get("HOME", "/tmp")) / ".cache/exllamav3/dense_gemm_tune.txt"


def seed_path() -> Path:
    return Path(__file__).resolve().parent.parent / "backends" / "tunable" / "dense_gemm_tune_seed.txt"


def seed(seed_file=None, path=None) -> int:
    """Put the shipped tuned solutions (backends/tunable/dense_gemm_tune_seed.txt: one line per (library tag, n, k, row class, pitch, fp32) key, tuned winners
    are bit-exact with the default path) in front of the tune cache for the keys it does not hold yet, so a fresh machine does not screen them inside a request.
    Lines of another rocBLAS build never match the running library's key: harmless. Seed lines go FIRST: prime() reads the library tag from the LAST line, which
    the C++ tuner appends. Call before the first dense GEMM of the process (the tuner reads the file once). Returns lines added."""
    src = Path(seed_file) if seed_file else seed_path()
    dst = Path(path) if path else tune_path()
    try:
        if not src.exists():
            return 0
        key = lambda ln: tuple(ln.split()[:6])
        old = dst.read_text().splitlines() if dst.exists() else []
        have = {key(l) for l in old if len(l.split()) == 7}
        new = [l for l in src.read_text().splitlines() if len(l.split()) == 7 and key(l) not in have]
        if new:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
            tmp.write_text("\n".join(new + old) + "\n")
            os.replace(tmp, dst)
        return len(new)
    except OSError:
        return 0


def seed_if_rocm() -> int:
    try:
        import torch
    except ImportError:
        return 0
    if not getattr(torch.version, "hip", None) or os.environ.get("EXL3_DENSE_GEMM_TUNE", "1") == "0":
        return 0
    return seed()


def missing_keys(lines, max_class: int) -> tuple[list, int]:
    """the (n, k, ldn, f32, class) keys of the cache's shapes that the cache lacks at the hot prefill class `max_class` (the only class primed:
    any other class is queued by the request that meets it and tuned at idle), and the number of shapes. A key is the full tuner key
    (ldn bit 0: ldc == n, bit 1: padded A pitch): prime builds operands with exactly those layouts, so a primed key is a key found."""
    shapes, have, tag = set(), set(), None
    for line in lines:
        f = line.split()
        if len(f) == 7:
            shapes.add((int(f[1]), int(f[2]), int(f[4]), int(f[5])))
            have.add((f[0], int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5])))
            tag = f[0]    # the last line carries the running library's tag (the C++ side appends)
    todo = [(n, k, ldn, f32, max_class) for n, k, ldn, f32 in sorted(shapes) if (tag, n, k, max_class, ldn, f32) not in have]
    return todo, len(shapes)


def prime(budget_s: float = 30.0, max_class: int = 4096, log=print) -> tuple[int, float]:
    try:
        import torch
    except ImportError:
        return 0, 0.0
    if not getattr(torch.version, "hip", None) or budget_s <= 0 or os.environ.get("EXL3_DENSE_GEMM_TUNE", "1") == "0":
        return 0, 0.0
    seed()
    path = tune_path()
    if not path.exists():
        return 0, 0.0
    try:
        from kyojin_core.ext import load_ext
        ext = load_ext()
        todo, total = missing_keys(path.read_text().splitlines(), max_class)
        if not todo:
            return 0, 0.0
        log(f"dense GEMM prime: {len(todo)} of {total} keys missing (budget {budget_s:.0f}s)")
        t0, done = time.perf_counter(), 0
        gen = torch.Generator(device="cuda").manual_seed(0)
        for n, k, ldn, f32, mc in todo:
            if time.perf_counter() - t0 > budget_s:
                break
            dt = torch.float32 if f32 else torch.half
            w = n if ldn & 1 else n + 64                    # key bit 0: ldc == n
            lda = k + 64 if ldn & 2 else k                  # key bit 1: padded A pitch (a key the old prime could never produce, so it never converged)
            need = (mc * lda + k * n) * 2 + mc * w * dt.itemsize
            if need > 0.2 * torch.cuda.mem_get_info()[0]:   # per-key buffers only; never crowd out a resident 100+ GB model
                continue
            # finite data: the tuner keeps only winners whose output equals the default's
            a = torch.empty(mc, lda, device="cuda", dtype=torch.half).normal_(0, 1, generator=gen)[:, :k]
            b = torch.empty(k, n, device="cuda", dtype=torch.half).normal_(0, 0.02, generator=gen)
            c = torch.empty(mc, w, device="cuda", dtype=dt)
            ext.hgemm_recon(a, b, c if ldn & 1 else c[:, :n])   # an unknown key is queued (tuning is off the request path), tuned just below
            del a, b, c
            if hasattr(ext, "hgemm_tune_pending"):
                ext.hgemm_tune_pending(1 << 20)
            done += 1
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return done, time.perf_counter() - t0
    except Exception as e:   # noqa: BLE001 - priming is best effort
        log(f"dense GEMM prime skipped: {type(e).__name__}: {e}")
        return 0, 0.0
