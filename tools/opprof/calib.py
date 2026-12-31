"""--calibrate: measured read bandwidth (sum over a big array) and sustained matmul peak, per device. GB/s and TFLOPS are decimal (1e9 / 1e12)."""
from __future__ import annotations

import time


def _best(fn, sync, n):
    fn(); sync()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    return min(ts)


def torch_calibrate(device: str, mib: int = 0, mm: int = 0, reps: int = 5) -> dict:
    import torch
    gpu = device != "cpu"
    sync = torch.cuda.synchronize if gpu else (lambda: None)
    mib = mib or (2048 if gpu else 256)
    dt = torch.float16 if gpu else torch.float32
    x = torch.ones(mib * 2**20 // torch.tensor([], dtype=dt).element_size(), dtype=dt, device=device)
    t = _best(lambda: x.sum(), sync, reps)
    bw = x.numel() * x.element_size() / t
    del x
    mm = mm or (8192 if gpu else 1024)
    a = torch.randn(mm, mm, dtype=dt, device=device); b = torch.randn(mm, mm, dtype=dt, device=device)
    t = _best(lambda: a @ b, sync, reps)
    return {"bandwidth_gbs": bw / 1e9, "flops_peak_tflops": 2 * mm ** 3 / t / 1e12,
            "method": f"read-sum {mib} MiB {str(dt).split('.')[-1]}; matmul {mm}^3 {str(dt).split('.')[-1]}; best of {reps}"}


def mlx_calibrate(mx, gb: int = 4) -> dict:
    import mac_ceiling_profile as cp
    return {"bandwidth_gbs": cp.probe_bw(mx, gb=gb) / 1e9, "flops_peak_tflops": cp.probe_flops(mx) / 1e12,
            "method": f"mac_ceiling_profile.probe_bw ({gb} GiB fp16 read-sum) + probe_flops (fp16 4096 matmul)"}
