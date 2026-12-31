"""Cold-weight sweep of _dense_gemv_k (bn, bk, warps) on the Nano decode shapes: us per call, % of the 238 GB/s read ceiling, bit-equal to the shipped config.
usage: python tools/dec_gemv_sweep.py"""
import itertools, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, triton
from kyojin_core.backends import fastops_triton as ft
dev = "cuda"; NC = 24
def launch(x, w, y, N, K, bn, bk, nw):
    ft._dense_gemv_k[(triton.cdiv(N, bn), 1)](x, w, w, y, N, K, HAS_BIAS=False, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw)
for N, K in ((3072, 4096), (3072, 1536), (3072, 12288), (3072, 768)):
    x = torch.randn(1, K, device=dev, dtype=torch.float32)
    ws = [torch.randn(N, K, device=dev, dtype=torch.bfloat16) for _ in range(NC)]
    ref = ft.dense_gemv(x, ws[0], out_dtype=torch.float32)
    res = []
    for bn, bk, nw in itertools.product((1, 2, 4), (256, 512, 1024, 2048), (1, 2, 4, 8)):
        if bk > K * 2 or (bn * bk) // (32 * nw) < 1: continue
        y = torch.empty(1, N, device=dev, dtype=torch.float32)
        try:
            launch(x, ws[0], y, N, K, bn, bk, nw); torch.cuda.synchronize()
            same = bool(torch.equal(y, ref))
            for i in range(NC): launch(x, ws[i], y, N, K, bn, bk, nw)
            torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
            for i in range(96): launch(x, ws[i % NC], y, N, K, bn, bk, nw)
            b.record(); torch.cuda.synchronize(); us = a.elapsed_time(b) / 96 * 1000
            res.append((us, bn, bk, nw, same))
        except Exception as e:
            pass
    fl = N * K * 2 / 238e3
    base = ft.dense_gemv(x, ws[0], out_dtype=torch.float32)
    print(f"== {N}x{K} floor {fl:.1f} us", flush=True)
    for us, bn, bk, nw, same in sorted(res)[:6]:
        print(f"   bn{bn} bk{bk} w{nw}: {us:6.1f} us ({fl / us * 100:3.0f}% ceil) bit-equal={same}", flush=True)
print("SWEEPDONE")
