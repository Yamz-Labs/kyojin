"""vha_postmix microbench (synthetic, no model): T rows, H heads, D per-head dim. Compares the shipped kernel (ieee dot) with dot-precision / tile / warps variants:
us per call, GB/s over (read + write of o), max abs diff vs the shipped output and vs an fp32 torch reference. usage: python tools/bench_vha_postmix.py [--T 2048] [--H 64] [--D 512]"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch, triton, triton.language as tl
from kyojin_core.backends import fuse_triton as F
ap = argparse.ArgumentParser(); ap.add_argument("--T", type=int, default=2048); ap.add_argument("--H", type=int, default=64); ap.add_argument("--D", type=int, default=512)
a = ap.parse_args()


@triton.jit
def _k(o_ptr, m_ptr, y_ptr, D, H: tl.constexpr, BD: tl.constexpr, PREC: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    h = tl.arange(0, H)
    g = tl.arange(0, H)
    d = c * BD + tl.arange(0, BD)
    m = tl.load(m_ptr + h[:, None] * H + g[None, :])
    o = tl.load(o_ptr + t * H * D + g[:, None] * D + d[None, :], mask=d[None, :] < D, other=0.0)
    if PREC == 0:
        acc = tl.dot(m, o, input_precision="ieee")
    else:
        acc = tl.dot(m, o)
    tl.store(y_ptr + t * H * D + h[:, None] * D + d[None, :], acc.to(y_ptr.dtype.element_ty), mask=d[None, :] < D)


def bench(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
    for _ in range(n): f()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n * 1e3


T, H, D = a.T, a.H, a.D
g = torch.Generator(device="cuda").manual_seed(0)
o = torch.randn(T, H * D, device="cuda", dtype=torch.float16, generator=g)
U = torch.randn(H, 8, device="cuda", dtype=torch.float32, generator=g) * 0.1; V = torch.randn(H, 8, device="cuda", dtype=torch.float32, generator=g) * 0.1
m = torch.addmm(torch.eye(H, device="cuda"), V, U.t()).half()
ref = torch.einsum("hg,tgd->thd", m.float(), o.view(T, H, D).float()).reshape(T, -1)
base = F.mix_heads(m, o.view(T, H, D)).reshape(T, -1)
byt = 2 * o.numel() * 2
print(f"T{T} H{H} D{D}: shipped {bench(lambda: F.mix_heads(m, o.view(T, H, D))):.0f} us (floor at 200 GB/s {byt / 200e3:.0f} us); err vs fp32 ref {(base.float() - ref).abs().max():.3e}")
o3 = o.view(T, H, D); mm = m.to(torch.float16)
yt = torch.matmul(mm, o3).reshape(T, -1)
print(f"torch.matmul(m, o) bmm: {bench(lambda: torch.matmul(mm, o3)):.0f} us; vs shipped max {(yt.float() - base.float()).abs().max():.2e}")
if D % 128 == 0:
    o_t = o3.permute(1, 0, 2).contiguous().view(H, T * D)  # layout probe only
    print(f"single GEMM m[H,H] @ o[H,T*D] (layout-free probe): {bench(lambda: mm @ o_t):.0f} us")
for prec in (1,):
    for bd in (256, 512):
        for nw in (8, 16):
            y = torch.empty_like(o)
            f = lambda: _k[(T, triton.cdiv(D, bd))](o, m, y, D, H=H, BD=bd, PREC=prec, num_warps=nw)
            try:
                us = bench(f)
            except Exception as ex:
                print(f"prec{prec} bd{bd} nw{nw}: fail {type(ex).__name__}"); continue
            print(f"prec{prec} bd{bd} nw{nw}: {us:.0f} us {byt / us / 1e3:.0f} GB/s; vs shipped max {(y.float() - base.float()).abs().max():.2e}; vs ref {(y.float() - ref).abs().max():.2e}", flush=True)
