"""micro-probe: CK fmha un-absorbed (hd256) vs V2 absorbed seg_prefill (da512+dr64), synthetic MLA prefill shapes. usage: python probe_ck_vs_seg.py H"""
import sys, time, torch
sys.path.insert(0, ".")
from kyojin_core.backends import ck_mla, triton_seg_prefill as sp
H = int(sys.argv[1]) if len(sys.argv) > 1 else 64
dev = "cuda"
def tm(f, n=5):
    f(); torch.cuda.synchronize(); t = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - t) / n * 1e6
print("ck available", ck_mla.available())
for T, N, W in [(2048, 2048, 0), (2048, 8192, 0), (2048, 8192, 128), (8192, 8192, 0)]:
    q = torch.randn(T, H, 256, device=dev, dtype=torch.float16) * 0.1
    k = torch.randn(N, H, 256, device=dev, dtype=torch.float16) * 0.1
    v = torch.randn(N, H, 256, device=dev, dtype=torch.float16)
    sink = torch.zeros(H, device=dev)
    ck = tm(lambda: ck_mla.fmha(q, k, v, 0.0625, sink, None, W))
    qa = torch.randn(T, H, 576, device=dev, dtype=torch.float16) * 0.1; K = torch.randn(N, 576, device=dev, dtype=torch.float16)
    pos = torch.arange(N - T, N, device=dev)
    hi = pos + 1; lo = (pos + 1 - W).clamp(min=0) if W else torch.zeros_like(hi)
    sg = tm(lambda: sp.seg_prefill(qa, K, lo, hi, 0.0625, sink, 512))
    vis = (T * (T + 1) / 2 + T * (N - T)) if not W else T * min(W, N)
    fl_ck = 2 * H * vis * (256 + 256); fl_sg = 2 * H * vis * (576 + 512)
    print(f"H{H} T{T} N{N} W{W}: CK {ck:.0f}us ({fl_ck/ck/1e6:.1f} TF) | seg_pf {sg:.0f}us ({fl_sg/sg/1e6:.1f} TF) | x{sg/ck:.2f}", flush=True)
