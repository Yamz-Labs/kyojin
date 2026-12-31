"""Shared test helpers for GPU-only backend tests."""
import statistics
import time



def cuda_ready():
    try:
        import torch
        from kyojin_core.backends.torch_kernels import CUDA as B
        return torch.cuda.is_available() and B.available()
    except Exception:                                       # noqa: BLE001
        return False


def bench_ms(fn, warmup: int, iters: int) -> float:
    import torch
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(ts))
